//! Fixed-shape Metal compute graphs backed by indirect command buffers.
//! Commands own their bindings, including the allocator's Arc, until the graph
//! is dropped. A graph can run repeatedly without re-encoding the dispatches.
use super::{MetalDevice, MetalError};
use crate::Result;
use candle_metal_kernels::{self as kernels, Source};
use metal::{
    objc::{runtime::Sel, Message},
    Buffer, ComputePipelineDescriptor, ComputePipelineState, IndirectCommandBuffer,
    IndirectCommandBufferDescriptor, Library, MTLGPUFamily, MTLIndirectCommandType,
    MTLResourceOptions, MTLResourceUsage, MTLSize, NSRange,
};
use std::sync::Arc;

pub struct MetalGraph {
    device: MetalDevice,
    commands: IndirectCommandBuffer,
    steps: u64,
    pipelines: Vec<ComputePipelineState>,
    buffers: Vec<(Arc<Buffer>, bool)>,
}

impl MetalGraph {
    pub fn supported(device: &MetalDevice) -> bool {
        device.device().supports_family(MTLGPUFamily::Apple7)
    }

    pub fn new(device: &MetalDevice, steps: usize) -> Result<Self> {
        if steps == 0 || !Self::supported(device) {
            crate::bail!("Metal graph requires compute ICB support and at least one dispatch")
        }
        let desc = IndirectCommandBufferDescriptor::new();
        // metal-rs 0.27 incorrectly assigns bit 4 to ConcurrentDispatch.
        // MTLIndirectCommandBuffer.h declares dispatchThreadgroups at bit 5.
        desc.set_command_types(MTLIndirectCommandType::from_bits_truncate(1 << 5));
        desc.set_inherit_buffers(false);
        desc.set_inherit_pipeline_state(false);
        desc.set_max_kernel_buffer_bind_count(19);
        let commands = device.device().new_indirect_command_buffer_with_descriptor(
            &desc,
            steps as u64,
            MTLResourceOptions::StorageModeShared,
        );
        Ok(Self {
            device: device.clone(),
            commands,
            steps: steps as u64,
            pipelines: Vec::with_capacity(steps),
            buffers: Vec::new(),
        })
    }

    /// Record a dependent compute dispatch with read-only inputs followed by
    /// one output buffer. Scalar arguments follow the buffers.
    /// Each occupies its own aligned slot and is bound at a distinct index.
    pub fn dispatch(
        &mut self,
        library: &Library,
        name: &str,
        buffers: &[&Arc<Buffer>],
        constants: &[u64],
        groups: MTLSize,
        threads: MTLSize,
    ) -> Result<()> {
        let index = self.pipelines.len() as u64;
        if buffers.is_empty() || index >= self.steps || buffers.len() + constants.len() > 19 {
            crate::bail!("Metal graph dispatch exceeds the descriptor limits")
        }
        let f = library
            .get_function(name, None)
            .map_err(crate::Error::Msg)?;
        let descriptor = ComputePipelineDescriptor::new();
        descriptor.set_compute_function(Some(&f));
        descriptor.set_support_indirect_command_buffers(true);
        let state = self
            .device
            .device()
            .new_compute_pipeline_state(&descriptor)
            .map_err(crate::Error::Msg)?;
        let command = self.commands.indirect_compute_command_at_index(index);
        command.set_compute_pipeline_state(&state);
        if index > 0 {
            command.set_barrier();
        }
        for (i, b) in buffers.iter().enumerate() {
            command.set_kernel_buffer(i as u64, Some(b), 0);
            let write = i + 1 == buffers.len();
            if let Some((_, writable)) = self.buffers.iter_mut().find(|(x, _)| Arc::ptr_eq(x, b)) {
                *writable |= write;
            } else {
                self.buffers.push((Arc::clone(b), write));
            }
        }
        if !constants.is_empty() {
            let params = self.device.new_buffer_with_data(constants)?;
            for i in 0..constants.len() {
                command.set_kernel_buffer(
                    (buffers.len() + i) as u64,
                    Some(&params),
                    (i * 8) as u64,
                );
            }
            self.buffers.push((params, false));
        }
        command.concurrent_dispatch_threadgroups(groups, threads);
        self.pipelines.push(state);
        Ok(())
    }

    /// Record the single-row variant of call_quantized_matmul_mv_t.
    pub fn quantized_mv(
        &mut self,
        w: &crate::quantized::QTensor,
        x: &Arc<Buffer>,
        out: &Arc<Buffer>,
    ) -> Result<()> {
        let (n, k) = w.shape().dims2()?;
        let (name, groups, threads) =
            kernels::quantized_mv_geometry(w.dtype().try_into()?, 1, 1, n);
        let lib = self
            .device
            .kernels()
            .load_library(self.device.device(), Source::Quantized)
            .map_err(MetalError::from)?;
        let (n, k) = (n as u64, k as u64);
        self.dispatch(
            &lib,
            name,
            &[&w.metal_buffer_arc()?, x, out],
            &[k, n, 1, 0, 0, 0, k, 1, 1, 0, 0, 0, n, 1, 1, 1],
            groups,
            threads,
        )
    }

    /// Replay with the same GPU addresses used at capture time. The caller
    /// orders producers and consumers on this device and owns the slots.
    pub fn replay(&self) -> Result<()> {
        if self.pipelines.len() as u64 != self.steps {
            crate::bail!("Incomplete Metal graph")
        }
        let guard = self.device.command_encoder()?;
        let encoder = guard.as_ref();
        // Only the last buffer of each dispatch is written. Constants and
        // weights are read-only. A scratch buffer can be both read and written.
        // Keep replay allocation-free. Pack reads from the front and writes
        // from the back, issuing at most two residency calls per chunk.
        for chunk in self.buffers.chunks(32) {
            let mut resources: [&metal::ResourceRef; 32] = [&chunk[0].0; 32];
            let (mut read, mut write) = (0, resources.len());
            for (buffer, writable) in chunk {
                if *writable {
                    write -= 1;
                    resources[write] = buffer;
                } else {
                    resources[read] = buffer;
                    read += 1;
                }
            }
            if read > 0 {
                encoder.use_resources(&resources[..read], MTLResourceUsage::Read);
            }
            if write < resources.len() {
                encoder.use_resources(
                    &resources[write..],
                    MTLResourceUsage::Read | MTLResourceUsage::Write,
                );
            }
        }
        // metal-rs 0.27 exposes this selector only on render encoders.
        // The compute encoder accepts the same ICB and NSRange ABI.
        unsafe {
            let _: () = encoder
                .send_message(
                    Sel::register("executeCommandsInBuffer:withRange:"),
                    (&*self.commands, NSRange::new(0, self.steps)),
                )
                .map_err(|e| crate::Error::Msg(e.to_string()))?;
        }
        Ok(())
    }
}
