//! Single-shot NCCL sum rank. Compile on the target architecture with rustc.
use std::{
    ffi::c_void,
    io::{Read, Write},
    ptr::null_mut,
};
#[repr(C)]
struct Id([u8; 128]);
#[link(name = "nccl")]
extern "C" {
    fn ncclGetUniqueId(id: *mut Id) -> i32;
    fn ncclCommInitRank(comm: *mut *mut c_void, size: i32, id: Id, rank: i32) -> i32;
    fn ncclAllReduce(
        src: *const c_void,
        dst: *mut c_void,
        count: usize,
        ty: i32,
        op: i32,
        comm: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    fn ncclCommDestroy(comm: *mut c_void) -> i32;
}
#[link(name = "cudart")]
extern "C" {
    fn cudaMalloc(dst: *mut *mut c_void, size: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
    fn cudaFree(p: *mut c_void) -> i32;
}
fn main() -> std::io::Result<()> {
    let mut args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<i32>().expect("integer"));
    let (rank, size, count) = (
        args.next().unwrap(),
        args.next().unwrap(),
        args.next().unwrap(),
    );
    assert!(
        (2..=64).contains(&size) && (0..size).contains(&rank) && (1..=16777216).contains(&count)
    );
    let mut id = Id([0; 128]);
    let mut input = std::io::stdin().lock();
    let mut output = std::io::stdout().lock();
    let mut values = vec![0u8; count as usize * 4];
    // The communicator ID is sent over SSH, followed by exactly count FP32 values.
    unsafe {
        if rank == 0 {
            assert_eq!(ncclGetUniqueId(&mut id), 0);
            output.write_all(&id.0)?;
            output.flush()?;
        } else {
            input.read_exact(&mut id.0)?;
        }
        input.read_exact(&mut values)?;
        let mut comm = null_mut();
        assert_eq!(ncclCommInitRank(&mut comm, size, id, rank), 0);
        let mut device = null_mut();
        assert_eq!(cudaMalloc(&mut device, values.len()), 0);
        assert_eq!(
            cudaMemcpy(device, values.as_ptr().cast(), values.len(), 1),
            0
        );
        // ncclFloat32 = 7, ncclSum = 0, default CUDA stream.
        assert_eq!(
            ncclAllReduce(device, device, count as usize, 7, 0, comm, null_mut()),
            0
        );
        assert_eq!(
            cudaMemcpy(values.as_mut_ptr().cast(), device, values.len(), 2),
            0
        );
        assert_eq!(cudaFree(device), 0);
        assert_eq!(ncclCommDestroy(comm), 0);
    }
    output.write_all(&values)
}
