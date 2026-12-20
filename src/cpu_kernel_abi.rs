//! Wire layout of `include/magnetar_cpu_kernel.h` for 64-bit native targets.
//! These declarations provide no authority to open a library or execute it.

use std::ffi::{c_char, c_void};

pub const ABI_VERSION: u32 = 1;
pub const F32: u32 = 1;
pub const BF16: u32 = 2;
pub const ATTR_I64: u32 = 1;
pub const ATTR_F64: u32 = 2;

/// Shape and strides are borrowed arrays of `rank` elements.
#[repr(C)]
pub struct TensorView {
    pub data: *const c_void,
    pub dtype: u32,
    pub rank: u32,
    pub shape: *const i64,
    pub strides: *const i64,
}

#[repr(C)]
pub struct TensorViewMut {
    pub data: *mut c_void,
    pub dtype: u32,
    pub rank: u32,
    pub shape: *const i64,
    pub strides: *const i64,
}

#[repr(C)]
pub struct Attribute {
    pub name: *const c_char,
    pub kind: u32,
    pub i: i64,
    pub f: f64,
}

#[repr(C)]
pub struct TaskRange {
    pub first: u64,
    pub count: u64,
    pub total: u64,
}

pub type KernelFn = unsafe extern "C" fn(
    *const TensorView,
    u32,
    *const TensorViewMut,
    u32,
    *const Attribute,
    u32,
    *mut c_void,
    u64,
    TaskRange,
) -> i32;

/// Use nullable function pointers so a missing callback can be rejected.
#[repr(C)]
pub struct Entry {
    pub operator_name: *const c_char,
    pub operator_version: u32,
    pub required_features: u64,
    pub workspace_bytes_per_task: u64,
    pub task_count: Option<unsafe extern "C" fn(*const TensorView, u32) -> u64>,
    pub run: Option<KernelFn>,
}

#[repr(C)]
pub struct Table {
    pub abi_version: u32,
    pub entry_count: u32,
    pub entries: *const Entry,
}

pub type TableFn = unsafe extern "C" fn() -> *const Table;

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<TensorView>() == 32 && align_of::<TensorView>() == 8);
    assert!(size_of::<TensorViewMut>() == 32 && align_of::<TensorViewMut>() == 8);
    assert!(offset_of!(TensorView, shape) == 16 && offset_of!(TensorViewMut, strides) == 24);
    assert!(size_of::<Attribute>() == 32 && offset_of!(Attribute, i) == 16);
    assert!(size_of::<TaskRange>() == 24 && offset_of!(TaskRange, total) == 16);
    assert!(size_of::<Entry>() == 48 && offset_of!(Entry, required_features) == 16);
    assert!(offset_of!(Entry, task_count) == 32 && offset_of!(Entry, run) == 40);
    assert!(size_of::<Table>() == 16 && offset_of!(Table, entries) == 8);
};
