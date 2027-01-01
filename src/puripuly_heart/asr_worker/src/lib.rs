mod engine;
mod pipe;

pub fn run_cli(args: &[String]) -> i32 {
    match args.get(1..) {
        Some([flag]) if flag == "--version" => {
            println!("{}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some([flag]) if flag == "--pipe" => pipe::run(),
        _ => 2,
    }
}
