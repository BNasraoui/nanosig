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
    run(|model, text| {
        let mut group = model.collection();
        for post in text.split('\0') {
            group.push(post).ok()?;
        }
        group.embed().ok()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn embed_post() -> *const f32 {
    run(|model, text| model.encode_post(text).ok())
}

fn run(encode: impl FnOnce(&Model, &str) -> Option<Vector>) -> *const f32 {
    MODEL.with(|cell| {
        let model = cell.get_or_init(|| {
            Model::from_bytes(include_bytes!(env!("NANOSIG_WEIGHTS"))).expect("invalid weights")
        });
        let vector = INPUT.with_borrow(|bytes| encode(model, std::str::from_utf8(bytes).ok()?));
        vector.map_or(std::ptr::null(), |v| {
            OUTPUT.with_borrow_mut(|out| {
                *out = v;
                out.as_ptr()
            })
        })
    })
}
