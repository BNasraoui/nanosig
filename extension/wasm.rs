//! Single worker, synchronous calls. JS copies the result before the next call.
use nanosig::{Model, Vector, WIDTH};
use std::cell::{OnceCell, RefCell};

thread_local! {
    static MODEL: OnceCell<Model> = const { OnceCell::new() };
    static INPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vector> = const { RefCell::new([0.; WIDTH]) };
}

#[unsafe(no_mangle)]
pub extern "C" fn width() -> usize {
    WIDTH
}

#[unsafe(no_mangle)]
pub extern "C" fn reserve(length: usize) -> *mut u8 {
    INPUT.with_borrow_mut(|bytes| {
        bytes.resize(length, 0);
        bytes.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn embed() -> *const f32 {
    MODEL.with(|cell| {
        let model = cell.get_or_init(|| {
            Model::from_bytes(include_bytes!(env!("NANOSIG_WEIGHTS"))).expect("invalid weights")
        });
        INPUT
            .with_borrow(|bytes| encode(model, bytes))
            .unwrap_or(std::ptr::null())
    })
}

fn encode(model: &Model, bytes: &[u8]) -> Option<*const f32> {
    let mut group = model.collection();
    for post in std::str::from_utf8(bytes).ok()?.split('\0') {
        group.push(post).ok()?;
    }
    let vector = group.embed().ok()?;
    Some(OUTPUT.with_borrow_mut(|out| {
        *out = vector;
        out.as_ptr()
    }))
}
