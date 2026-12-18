use nanosig::Model;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("provide a packed NanoSig checkpoint path")?;
    let model = Model::from_bytes(&std::fs::read(path)?)?;
    let score = model.similarity(
        &["Rain again!", "Where did I leave my coat?"],
        &["Sunshine at last.", "I took the long way home."],
    )?;
    println!("Raw cosine {score:.5}");
    Ok(())
}
