// Pinned host buffers that back offloaded tensors.
//
// When a tensor is offloaded from the accelerator to the host, its data is
// copied into a pinned buffer allocated with cuMemAllocHost. Pinned memory
// makes the later host-to-device copy asynchronous and faster than a page-
// able allocation, which matters when reloading model layers during
// inference.

#[cfg(feature = "cuda")]
use crate::cpu_backend::CpuDevice;
#[cfg(feature = "cuda")]
use crate::cuda::cudarc::driver::{result, DevicePtr, DeviceRepr};
#[cfg(feature = "cuda")]
use crate::cuda_backend::{CudaStorage, CudaStorageSlice};
#[cfg(feature = "cuda")]
use crate::{CpuStorageRef, DType, Device, Result, Storage, WithDType};
#[cfg(feature = "cuda")]
use half::{bf16, f16};

//solution for fast cpu offloading
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub struct OffloadBuffer {
    ptr_host: *mut core::ffi::c_void,
    len: usize,
    pub cpu_device: CpuDevice,
    pub from_device: crate::Device,
    dtype: DType,
}

#[cfg(feature = "cuda")]
unsafe impl Send for OffloadBuffer {}
#[cfg(feature = "cuda")]
unsafe impl Sync for OffloadBuffer {}

// No-op stand-in so that Tensor can carry the offload field on builds
// without the cuda feature.
#[cfg(not(feature = "cuda"))]
pub struct OffloadBuffer;

#[cfg(feature = "cuda")]
pub fn storage_from_buffer<T: WithDType + DeviceRepr>(
    s: *mut T,
    len: usize,
    dev: &crate::CudaDevice,
) -> Result<CudaStorage> {
    let src = unsafe { std::slice::from_raw_parts(s, len) };
    let slice = match T::cpu_storage_ref(src) {
        CpuStorageRef::U8(_) => {
            let data = unsafe { dev.alloc::<u8>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::U8(data)
        }
        CpuStorageRef::U32(_) => {
            let data = unsafe { dev.alloc::<u32>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::U32(data)
        }
        CpuStorageRef::I64(_) => {
            let data = unsafe { dev.alloc::<i64>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::I64(data)
        }
        CpuStorageRef::BF16(_) => {
            let data = unsafe { dev.alloc::<bf16>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::BF16(data)
        }
        CpuStorageRef::F16(_) => {
            let data = unsafe { dev.alloc::<f16>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::F16(data)
        }
        CpuStorageRef::F32(_) => {
            let data = unsafe { dev.alloc::<f32>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::F32(data)
        }
        CpuStorageRef::F64(_) => {
            let data = unsafe { dev.alloc::<f64>(len) }?;
            let stream = dev.cuda_stream();
            let (ptr, sync) = data.device_ptr(&stream);
            unsafe {
                let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
            }
            drop(sync);
            CudaStorageSlice::F64(data)
        }
        _ => {
            return Err(crate::Error::Msg(
                "unsupported cpu storage reference for tensor offloading".to_string(),
            ))
        }
    };
    Ok(crate::cuda_backend::CudaStorage {
        slice,
        device: dev.clone(),
    })
}

#[cfg(feature = "cuda")]
#[allow(unused_assignments)]
impl OffloadBuffer {
    pub fn new<T: WithDType>(
        src: &[T],
        dtype: DType,
        cpu_device: &CpuDevice,
        from_device: &Device,
    ) -> Result<Self> {
        let size = std::mem::size_of_val(src);
        let mut ptr_host = std::ptr::null_mut();
        unsafe {
            ptr_host = result::malloc_host(size, 1).unwrap();
            std::ptr::copy(src.as_ptr() as *mut core::ffi::c_void, ptr_host, size);
        }
        Ok(OffloadBuffer {
            ptr_host,
            dtype,
            len: src.len(),
            cpu_device: cpu_device.clone(),
            from_device: from_device.clone(),
        })
    }

    pub fn reload(&self) -> Result<crate::Storage> {
        let storage = match &self.from_device {
            Device::Cuda(dev) => match self.dtype {
                DType::BF16 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut bf16,
                    self.len,
                    dev,
                )?),
                DType::F16 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut f16,
                    self.len,
                    dev,
                )?),
                DType::F32 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut f32,
                    self.len,
                    dev,
                )?),
                DType::U8 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut u8,
                    self.len,
                    dev,
                )?),
                DType::U32 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut u32,
                    self.len,
                    dev,
                )?),
                DType::I64 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut i64,
                    self.len,
                    dev,
                )?),
                DType::F64 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut f64,
                    self.len,
                    dev,
                )?),
                DType::F8E8M0 => Storage::Cuda(storage_from_buffer(
                    self.ptr_host as *mut u8,
                    self.len,
                    dev,
                )?),
                DType::F8E4M3 => {
                    let data = unsafe { dev.alloc::<float8::F8E4M3>(self.len) }?;
                    let stream = dev.cuda_stream();
                    let (ptr, sync) = data.device_ptr(&stream);
                    let src = unsafe {
                        std::slice::from_raw_parts(self.ptr_host as *const float8::F8E4M3, self.len)
                    };
                    unsafe {
                        let _ = result::memcpy_htod_async(ptr, src, stream.cu_stream());
                    }
                    drop(sync);
                    Storage::Cuda(crate::cuda_backend::CudaStorage {
                        slice: CudaStorageSlice::F8E4M3(data),
                        device: dev.clone(),
                    })
                }
                _ => {
                    return Err(crate::Error::Msg(format!(
                        "unsupported dtype for tensor offloading: {:?}",
                        self.dtype
                    )))
                }
            },
            _ => {
                panic!("not supported device for cpu offloading")
            }
        };
        Ok(storage)
    }
}

#[cfg(feature = "cuda")]
impl Drop for OffloadBuffer {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr_host.is_null() {
                let _ = result::free_host(self.ptr_host);
                self.ptr_host = core::ptr::null_mut();
            }
        }
    }
}
