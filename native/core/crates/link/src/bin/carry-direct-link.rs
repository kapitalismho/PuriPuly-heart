fn main() {
    let words: Vec<String> = std::env::args().collect();
    let bootstrap = words
        .windows(2)
        .filter(|pair| pair[0] == "--bootstrap")
        .map(|pair| pair[1].clone())
        .collect();
    std::process::exit(puripuly_link::run_helper(bootstrap));
}
