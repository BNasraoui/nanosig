use super::*;

fn fixture() -> Model {
    // Synthetic head bias only. No trained parameters or text fixtures.
    let mut blob = vec![0u8; Model::PACKED_BYTES];
    let bias = Model::PACKED_BYTES - size_of::<Vector>();
    blob[bias..bias + 4].copy_from_slice(&1f32.to_le_bytes());
    Model::from_bytes(&blob).unwrap()
}

#[test]
fn rejects_invalid_weights() {
    assert!(Model::from_bytes(&[]).is_err());
    let mut invalid = vec![0u8; Model::PACKED_BYTES];
    invalid[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Model::from_bytes(&invalid).is_err());
    let empty = Model::from_bytes(&vec![0; Model::PACKED_BYTES]).unwrap();
    assert!(empty.embed(&["Sample"]).is_err());
}

#[test]
fn checks_post_boundaries() {
    let model = fixture();
    assert!(model.embed(&[]).is_err());
    assert!(model.embed(&["x"; 101]).is_err());
    assert!(model.embed(&[" "]).is_err());
    assert!(model.embed(&["a\0b"]).is_err());
}

#[test]
fn runs_full_batch_and_long_unicode_input() {
    let model = fixture();
    let text = "雪".repeat(101);
    let a = model.embed(&[text.as_str(); 100]).unwrap();
    assert_eq!(a[0].to_bits(), 1_f32.to_bits());
    let score = model.similarity(&["Sample"], &["Sample"]).unwrap();
    assert_eq!(score.to_bits(), 1_f32.to_bits());
}
