fn main() -> std::process::ExitCode {
    let code = ounce_cli::main_with_args(std::env::args_os());
    // An exit status is one byte; anything else the command line returned
    // is a failure all the same.
    std::process::ExitCode::from(u8::try_from(code).unwrap_or(1))
}
