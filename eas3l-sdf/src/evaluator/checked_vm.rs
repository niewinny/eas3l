//! Mode-specific state: the ordinary VM instantiates the unit state.
use super::checked::TapeError;
use super::MAX_POINT_STACK;

pub(super) trait VmPolicy {
    const CHECKED: bool;
    type State: Default;
    type Output;
    fn finish(value: (f64, [f32; 3])) -> Self::Output;
    fn fail(error: TapeError) -> Self::Output;
    fn save(state: &mut Self::State, level: usize, bias: f64, at: usize) -> Result<(), TapeError>;
    fn restore(state: &Self::State, level: usize) -> f64;
}

pub(super) struct LegacyVm;
impl VmPolicy for LegacyVm {
    const CHECKED: bool = false;
    type State = ();
    type Output = (f64, [f32; 3]);
    fn finish(value: Self::Output) -> Self::Output {
        value
    }
    fn fail(error: TapeError) -> Self::Output {
        panic!("infallible raw tape API cannot evaluate unadmitted new opcodes: {error}")
    }
    fn save(_: &mut (), _: usize, _: f64, at: usize) -> Result<(), TapeError> {
        Err(TapeError::unsupported(
            at,
            "new opcodes require a checked immutable tape",
        ))
    }
    fn restore(_: &(), _: usize) -> f64 {
        unreachable!("legacy VM has no frame state")
    }
}

#[derive(Default)]
pub(super) struct FrameBias {
    bias: [f64; MAX_POINT_STACK],
}
pub(super) struct CheckedVm;
impl VmPolicy for CheckedVm {
    const CHECKED: bool = true;
    type State = FrameBias;
    type Output = Result<(f64, [f32; 3]), TapeError>;
    fn finish(value: (f64, [f32; 3])) -> Self::Output {
        Ok(value)
    }
    fn fail(error: TapeError) -> Self::Output {
        Err(error)
    }
    fn save(state: &mut FrameBias, level: usize, bias: f64, _: usize) -> Result<(), TapeError> {
        state.bias[level] = bias;
        Ok(())
    }
    fn restore(state: &FrameBias, level: usize) -> f64 {
        state.bias[level]
    }
}
