//! Print ``SCHEMA_BUILD_HASH`` (default) or ``WHEEL_STATE_HASH``
//! (``print-hash wheel``) to stdout. Driven by
//! ``scripts/build_wheels.sh`` to regenerate ``engine/_build_hash.py``
//! and ``engine/_wheel_state.py`` after each cargo build, so the
//! addon's expected hashes stay in lockstep with the compiled wheel.
//!
//! Output is the raw 64-char hex string with no trailing newline,
//! suitable for direct embedding into a Python source file.
//! `wheel` requires `--features native-provenance`; without that feature the
//! command fails without producing a placeholder hash.

fn main() {
    let which = std::env::args().nth(1);
    match which.as_deref() {
        None | Some("schema") => print!("{}", eas3l_schema::formats::SCHEMA_BUILD_HASH),
        Some("wheel") => {
            #[cfg(feature = "native-provenance")]
            print!("{}", eas3l_schema::formats::WHEEL_STATE_HASH);
            #[cfg(not(feature = "native-provenance"))]
            {
                eprintln!(
                    "print-hash: wheel requires --features native-provenance; \
                     no whole-workspace hash was computed"
                );
                std::process::exit(2);
            }
        }
        Some(other) => {
            eprintln!("print-hash: unknown selector {other:?} (expected: schema | wheel)");
            std::process::exit(2);
        }
    }
}
