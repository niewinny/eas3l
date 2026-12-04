//! Emit a complete query module using only eas3l-wgsl and its schema dependency.
//! No graphics API or Chisel renderer is imported or initialized.

#[path = "support/query.rs"]
mod query;

fn main() {
    print!("{}", query::compose(16, true));
}
