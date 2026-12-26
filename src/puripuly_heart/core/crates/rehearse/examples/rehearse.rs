use clap::Parser;

#[derive(Parser)]
enum Command {
    Rehearse(puripuly_rehearse::Arguments),
}

fn main() {
    let Command::Rehearse(arguments) = Command::parse();
    std::process::exit(puripuly_rehearse::run(arguments));
}
