//! Sketch commands and the editing session: previews, commits, undo and redo.
//!
//! The session hands out one workspace object per native workspace it keeps:
//! the current one, a preview's, and every one in its history, so a commit
//! returns the very workspace its preview showed and undo returns the one
//! shown before. A preview never raises for a refused command; it comes back
//! invalid, with the refusal's code, message and solver report.
use crate::py_sketch_common::{error, from_python, sketch_error};
use crate::py_sketch_document::{SketchModel, Workspace};
use crate::py_sketch_errors::{mapped, raised, CommandError};
use crate::py_sketch_interaction::DrawingIntent;
use crate::py_sketch_solver::SolveReport;
use eas3l_kernel::sketch::{
    self,
    commands::{self, Command, CommandResult},
    document,
};
use eas3l_model::sketch::{Domain, Plane, Workspace as WorkspaceValue};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use pyo3::IntoPyObjectExt;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

fn command_class(py: Python<'_>) -> Bound<'_, pyo3::types::PyType> {
    py.get_type::<CommandError>()
}

/// A coded native `ValueError` as a `CommandError`, as `_native.call` mapped it.
fn command_mapped(py: Python<'_>, failure: PyErr) -> PyErr {
    mapped(py, failure, &command_class(py))
}

/// A native command refusal as a `CommandError` carrying its solver report.
fn command_refused(py: Python<'_>, failure: commands::CommandError) -> PyErr {
    let raised = raised(
        &command_class(py),
        &failure.error.code,
        &failure.error.message,
        &failure.error.source_ids,
    );
    if let Some(report) = failure.report {
        let report = match SolveReport::object(py, &report) {
            Ok(report) => report,
            Err(error) => return error,
        };
        if let Err(error) = raised.value(py).setattr("report", report) {
            return error;
        }
    }
    raised
}

fn command_result<T>(py: Python<'_>, value: CommandResult<T>) -> PyResult<T> {
    value.map_err(|failure| command_refused(py, failure))
}

fn checked<T>(py: Python<'_>, value: sketch::Result<T>) -> PyResult<T> {
    value.map_err(|e| command_mapped(py, sketch_error(py, e)))
}

/// What a preview would commit: the candidate workspace, or why there is none.
#[pyclass(module = "eas3l_native.sketch", frozen, skip_from_py_object)]
pub struct CommandPreview {
    native: Option<Arc<commands::CommandPreview>>,
    generation: Py<PyAny>,
    workspace: Py<PyAny>,
    code: Py<PyAny>,
    message: Py<PyAny>,
    report: Py<PyAny>,
    created: Py<PyAny>,
}

impl CommandPreview {
    fn workspace_identity(&self, py: Python<'_>) -> Option<usize> {
        self.workspace
            .bind(py)
            .cast::<Workspace>()
            .ok()
            .map(|w| Arc::as_ptr(&w.get().inner) as usize)
    }
}

#[pymethods]
impl CommandPreview {
    #[getter]
    fn generation(&self, py: Python<'_>) -> Py<PyAny> {
        self.generation.clone_ref(py)
    }
    #[getter]
    fn workspace(&self, py: Python<'_>) -> Py<PyAny> {
        self.workspace.clone_ref(py)
    }
    #[getter]
    fn code(&self, py: Python<'_>) -> Py<PyAny> {
        self.code.clone_ref(py)
    }
    #[getter]
    fn message(&self, py: Python<'_>) -> Py<PyAny> {
        self.message.clone_ref(py)
    }
    #[getter]
    fn report(&self, py: Python<'_>) -> Py<PyAny> {
        self.report.clone_ref(py)
    }
    /// The ids the commands created, by the name each command gave them.
    #[getter]
    fn created(&self, py: Python<'_>) -> Py<PyAny> {
        self.created.clone_ref(py)
    }
    /// A candidate workspace, and no refusal.
    #[getter]
    fn valid(&self, py: Python<'_>) -> PyResult<bool> {
        Ok(!self.workspace.is_none(py) && self.code.bind(py).eq("OK")?)
    }
    /// A copy with fields replaced; not the session's pending preview, so it
    /// cannot be committed.
    #[pyo3(signature = (**changes))]
    fn __replace__(&self, py: Python<'_>, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut copy = Self {
            native: self.native.clone(),
            generation: self.generation.clone_ref(py),
            workspace: self.workspace.clone_ref(py),
            code: self.code.clone_ref(py),
            message: self.message.clone_ref(py),
            report: self.report.clone_ref(py),
            created: self.created.clone_ref(py),
        };
        if let Some(changes) = changes {
            for (key, value) in changes.iter() {
                let slot = match key.extract::<String>()?.as_str() {
                    "generation" => &mut copy.generation,
                    "workspace" => &mut copy.workspace,
                    "code" => &mut copy.code,
                    "message" => &mut copy.message,
                    "report" => &mut copy.report,
                    "created" => &mut copy.created,
                    other => {
                        return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                            "CommandPreview has no field {other:?}"
                        )))
                    }
                };
                *slot = value.unbind();
            }
        }
        Ok(copy)
    }
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "CommandPreview(generation={}, workspace={}, code={}, message={}, report={}, created={})",
            self.generation.bind(py).repr()?,
            self.workspace.bind(py).repr()?,
            self.code.bind(py).repr()?,
            self.message.bind(py).repr()?,
            self.report.bind(py).repr()?,
            self.created.bind(py).repr()?,
        ))
    }
}

/// The session's workspace objects, in the two layers the kernel had: the
/// native views (the initial one and each kept by a commit or activation,
/// plus the last one built) decide which model objects a new view reuses;
/// the remembered views and the pending preview decide which object a read
/// returns.
struct State {
    session: commands::Eas3lSession,
    /// By native identity: the initial view and those history keeps.
    native_views: BTreeMap<usize, Py<Workspace>>,
    /// The last view built for a value no native view held.
    last_built: Option<Py<Workspace>>,
    /// By native identity: every view a read, commit, undo or redo returned.
    views: BTreeMap<usize, Py<Workspace>>,
    pending: Option<Py<CommandPreview>>,
}

impl State {
    fn new(
        session: commands::Eas3lSession,
        initial: Py<Workspace>,
        remembered: bool,
        py: Python<'_>,
    ) -> Self {
        let key = Arc::as_ptr(&initial.get().inner) as usize;
        let mut views = BTreeMap::new();
        if remembered {
            views.insert(key, initial.clone_ref(py));
        }
        Self {
            session,
            native_views: BTreeMap::from([(key, initial)]),
            last_built: None,
            views,
            pending: None,
        }
    }

    /// The native layer's view of a workspace: kept, the last built, or built
    /// now reusing the model objects of the last built or the current view.
    fn native_view(
        &mut self,
        py: Python<'_>,
        workspace: Arc<WorkspaceValue>,
    ) -> PyResult<Py<Workspace>> {
        let key = Arc::as_ptr(&workspace) as usize;
        if let Some(view) = self.native_views.get(&key) {
            return Ok(view.clone_ref(py));
        }
        if let Some(last) = &self.last_built {
            if Arc::ptr_eq(&last.get().inner, &workspace) {
                return Ok(last.clone_ref(py));
            }
        }
        let current = Arc::as_ptr(&self.session.workspace) as usize;
        let previous = self
            .last_built
            .as_ref()
            .or_else(|| self.native_views.get(&current))
            .map(|view| view.get().sketches_tuple(py));
        let view = Py::new(
            py,
            Workspace::from_inner(py, workspace, previous.as_ref(), None)?,
        )?;
        self.last_built = Some(view.clone_ref(py));
        Ok(view)
    }

    /// Keep the native view of `workspace` and forget those history dropped.
    fn native_retain_history(
        &mut self,
        py: Python<'_>,
        workspace: Arc<WorkspaceValue>,
    ) -> PyResult<Py<Workspace>> {
        let view = self.native_view(py, workspace)?;
        self.native_views
            .insert(Arc::as_ptr(&view.get().inner) as usize, view.clone_ref(py));
        let retained = self.session.snapshot_identities();
        self.native_views.retain(|id, _| retained.contains(id));
        self.last_built = None;
        Ok(view)
    }

    /// The object a read returns for a native view: remembered, the pending
    /// preview's, or the native view itself.
    fn python_view(
        &mut self,
        py: Python<'_>,
        native: Py<Workspace>,
        remember: bool,
    ) -> Py<Workspace> {
        let key = Arc::as_ptr(&native.get().inner) as usize;
        let mut value = self.views.get(&key).map(|view| view.clone_ref(py));
        if value.is_none() {
            if let Some(pending) = &self.pending {
                if pending.get().workspace_identity(py) == Some(key) {
                    value = pending
                        .get()
                        .workspace
                        .bind(py)
                        .cast::<Workspace>()
                        .ok()
                        .map(|view| view.clone().unbind());
                }
            }
        }
        let value = value.unwrap_or(native);
        if remember {
            self.views.insert(key, value.clone_ref(py));
        }
        value
    }

    fn read(&mut self, py: Python<'_>, workspace: Arc<WorkspaceValue>) -> PyResult<Py<Workspace>> {
        let native = self.native_view(py, workspace)?;
        Ok(self.python_view(py, native, true))
    }

    fn retain_history_views(&mut self) {
        let retained = self.session.snapshot_identities();
        self.views.retain(|id, _| retained.contains(id));
    }
}

fn poisoned(py: Python<'_>) -> PyErr {
    command_mapped(
        py,
        error(
            py,
            "SESSION_POISONED",
            "native sketch state lock was poisoned",
        ),
    )
}

fn lock<'a>(py: Python<'_>, mutex: &'a Mutex<State>) -> PyResult<MutexGuard<'a, State>> {
    mutex.lock().map_err(|_| poisoned(py))
}

/// A sketch-editing session over one workspace, with history.
#[pyclass(module = "eas3l_native.sketch", frozen)]
pub struct Eas3lSession {
    state: Mutex<State>,
}

impl Eas3lSession {
    fn preview_from(
        &self,
        py: Python<'_>,
        preview: Arc<commands::CommandPreview>,
    ) -> PyResult<Py<CommandPreview>> {
        let mut state = lock(py, &self.state)?;
        let workspace = match &preview.workspace {
            Some(workspace) => {
                let native = state.native_view(py, workspace.clone())?;
                state.python_view(py, native, false).into_any()
            }
            None => py.None(),
        };
        let report = match &preview.report {
            Some(report) => SolveReport::object(py, report)?.into_any(),
            None => py.None(),
        };
        let created = PyDict::new(py);
        for (name, id) in &preview.created {
            created.set_item(name, id)?;
        }
        let value = Py::new(
            py,
            CommandPreview {
                generation: preview.generation.into_py_any(py)?,
                workspace,
                code: PyString::new(py, &preview.code).into_any().unbind(),
                message: PyString::new(py, &preview.message).into_any().unbind(),
                report,
                created: created.into_any().unbind(),
                native: Some(preview),
            },
        )?;
        state.pending = Some(value.clone_ref(py));
        Ok(value)
    }

    /// The invalid preview of a refusal: the session cancels its pending preview.
    fn invalid(&self, py: Python<'_>, failure: PyErr) -> PyResult<Py<CommandPreview>> {
        let mut state = lock(py, &self.state)?;
        state.session.cancel();
        state.last_built = None;
        let value = failure.value(py);
        let code = match value.getattr("code") {
            Ok(code) => code,
            Err(_) => "INVALID_EDIT".into_bound_py_any(py)?,
        };
        let report = value
            .getattr("report")
            .unwrap_or_else(|_| py.None().into_bound(py));
        let preview = Py::new(
            py,
            CommandPreview {
                native: None,
                generation: state.session.generation.into_py_any(py)?,
                workspace: py.None(),
                code: code.unbind(),
                message: value.str()?.into_any().unbind(),
                report: report.unbind(),
                created: PyDict::new(py).into_any().unbind(),
            },
        )?;
        state.pending = Some(preview.clone_ref(py));
        Ok(preview)
    }

    fn funnel(
        &self,
        py: Python<'_>,
        result: PyResult<Py<CommandPreview>>,
    ) -> PyResult<Py<CommandPreview>> {
        match result {
            Ok(preview) => Ok(preview),
            Err(failure)
                if failure.is_instance_of::<PyValueError>(py)
                    || failure.is_instance_of::<PyKeyError>(py) =>
            {
                self.invalid(py, failure)
            }
            Err(failure) => Err(failure),
        }
    }

    fn preview_candidate(
        &self,
        py: Python<'_>,
        candidate: &Bound<'_, PyAny>,
    ) -> PyResult<Py<CommandPreview>> {
        let candidate = candidate.cast::<Workspace>().map_err(|_| {
            raised(
                &command_class(py),
                "INVALID_WORKSPACE",
                "command must return a workspace",
                &[],
            )
        })?;
        let value = candidate.get().inner.clone();
        let preview = py
            .detach(|| {
                self.state
                    .lock()
                    .map(|mut state| state.session.preview_workspace(value))
                    .map_err(|_| ())
            })
            .map_err(|_| poisoned(py))?;
        self.preview_from(py, preview)
    }
}

#[pymethods]
impl Eas3lSession {
    #[new]
    #[pyo3(signature = (workspace = None))]
    fn new(py: Python<'_>, workspace: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let workspace = match workspace {
            Some(workspace) => Some(workspace.cast::<Workspace>().map_err(|_| {
                raised(
                    &command_class(py),
                    "INVALID_WORKSPACE",
                    "expected an Eas3l workspace",
                    &[],
                )
            })?),
            None => None,
        };
        let value = match workspace {
            Some(workspace) => workspace.get().inner.clone(),
            None => Arc::new(WorkspaceValue::default()),
        };
        let session = command_result(py, py.detach(|| commands::Eas3lSession::new(value)))?;
        let (initial, remembered) = match workspace {
            Some(workspace) => (workspace.clone().unbind(), true),
            None => (
                Py::new(
                    py,
                    Workspace::from_inner(py, session.workspace.clone(), None, None)?,
                )?,
                false,
            ),
        };
        Ok(Self {
            state: Mutex::new(State::new(session, initial, remembered, py)),
        })
    }

    /// A session over a saved workspace's text.
    #[staticmethod]
    fn from_json(py: Python<'_>, text: &str) -> PyResult<Self> {
        let session = command_result(py, py.detach(|| commands::Eas3lSession::from_json(text)))?;
        let initial = Py::new(
            py,
            Workspace::from_inner(py, session.workspace.clone(), None, None)?,
        )?;
        Ok(Self {
            state: Mutex::new(State::new(session, initial, false, py)),
        })
    }

    #[getter]
    fn workspace(&self, py: Python<'_>) -> PyResult<Py<Workspace>> {
        let mut state = lock(py, &self.state)?;
        let workspace = state.session.workspace.clone();
        state.read(py, workspace)
    }
    #[getter]
    fn generation(&self, py: Python<'_>) -> PyResult<u64> {
        Ok(lock(py, &self.state)?.session.generation)
    }

    /// The commands' candidate workspace; a refusal is an invalid preview, never an exception.
    fn preview_commands(
        &self,
        py: Python<'_>,
        commands: &Bound<'_, PyAny>,
    ) -> PyResult<Py<CommandPreview>> {
        let result = (|| {
            let commands: Vec<Command> = match from_python(commands, "INVALID_SCHEMA") {
                Ok(commands) => commands,
                Err(failure) => {
                    let mut state = lock(py, &self.state)?;
                    state.session.cancel();
                    state.last_built = None;
                    return Err(command_mapped(py, failure));
                }
            };
            let preview = py
                .detach(|| {
                    self.state
                        .lock()
                        .map(|mut state| state.session.preview_commands(&commands))
                        .map_err(|_| ())
                })
                .map_err(|_| poisoned(py))?;
            self.preview_from(py, preview)
        })();
        self.funnel(py, result)
    }

    /// The candidate `edit(workspace)` returns; a refusal is an invalid preview.
    fn preview(&self, py: Python<'_>, edit: &Bound<'_, PyAny>) -> PyResult<Py<CommandPreview>> {
        let result = (|| {
            let current = self.workspace(py)?;
            let candidate = edit.call1((current,))?;
            self.preview_candidate(py, &candidate)
        })();
        self.funnel(py, result)
    }

    /// The candidate with one sketch replaced by `edit(sketch)`.
    #[pyo3(signature = (edit, sketch_id = None))]
    fn preview_model(
        &self,
        py: Python<'_>,
        edit: &Bound<'_, PyAny>,
        sketch_id: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<CommandPreview>> {
        let result = (|| {
            let current = self.workspace(py)?.into_bound(py);
            let model = current.call_method1("sketch", (sketch_id,))?;
            if model.is_none() {
                return Err(raised(
                    &command_class(py),
                    "MISSING_SKETCH",
                    "choose a sketch first",
                    &[],
                ));
            }
            let edited = edit.call1((model,))?;
            let candidate = current.call_method1("with_sketch", (edited,))?;
            self.preview_candidate(py, &candidate)
        })();
        self.funnel(py, result)
    }

    /// Publish the pending preview: the workspace it showed.
    fn commit(&self, py: Python<'_>, preview: &Bound<'_, PyAny>) -> PyResult<Py<Workspace>> {
        let stale = || {
            raised(
                &command_class(py),
                "STALE_PREVIEW",
                "preview was superseded, undone or cancelled",
                &[],
            )
        };
        let preview = preview.cast::<CommandPreview>().map_err(|_| stale())?;
        let mut state = lock(py, &self.state)?;
        let pending = state
            .pending
            .as_ref()
            .is_some_and(|pending| pending.bind(py).is(preview));
        if !pending {
            return Err(stale());
        }
        let this = preview.get();
        if !this.valid(py)? {
            let failure = command_class(py).call1((
                this.code.bind(py),
                this.message.bind(py),
                this.report.bind(py),
            ))?;
            return Err(PyErr::from_value(failure));
        }
        let native = this.native.clone().ok_or_else(stale)?;
        let workspace = command_result(py, state.session.commit(&native))?;
        let native = state.native_retain_history(py, workspace)?;
        let view = state.python_view(py, native, true);
        state.retain_history_views();
        state.pending = None;
        Ok(view)
    }

    fn cancel(&self, py: Python<'_>) -> PyResult<()> {
        let mut state = lock(py, &self.state)?;
        state.session.cancel();
        state.last_built = None;
        state.pending = None;
        Ok(())
    }

    #[pyo3(signature = (sketch_id = None))]
    fn activate(&self, py: Python<'_>, sketch_id: Option<String>) -> PyResult<()> {
        let mut state = lock(py, &self.state)?;
        command_result(py, state.session.activate(sketch_id))?;
        let workspace = state.session.workspace.clone();
        state.native_retain_history(py, workspace.clone())?;
        state.pending = None;
        state.read(py, workspace)?;
        state.retain_history_views();
        Ok(())
    }

    fn undo(&self, py: Python<'_>) -> PyResult<Py<Workspace>> {
        let mut state = lock(py, &self.state)?;
        let workspace = state.session.undo();
        state.last_built = None;
        state.pending = None;
        state.read(py, workspace)
    }

    fn redo(&self, py: Python<'_>) -> PyResult<Py<Workspace>> {
        let mut state = lock(py, &self.state)?;
        let workspace = state.session.redo();
        state.last_built = None;
        state.pending = None;
        state.read(py, workspace)
    }
}

fn model_of<'a, 'py>(model: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, SketchModel>> {
    model.cast::<SketchModel>().map_err(|_| {
        raised(
            &command_class(model.py()),
            "INVALID_MODEL",
            "expected a saved sketch model",
            &[],
        )
    })
}

/// One command applied to `model` alone; the same model object when nothing changed.
fn edit<'py>(
    model: &Bound<'py, PyAny>,
    kind: &str,
    parameters: &[(&str, Bound<'py, PyAny>)],
) -> PyResult<Py<SketchModel>> {
    let py = model.py();
    let model = model_of(model)?;
    let packet = PyDict::new(py);
    packet.set_item("kind", kind)?;
    packet.set_item("sketch_id", model.getattr("id")?)?;
    for (name, value) in parameters {
        packet.set_item(name, value)?;
    }
    let command: Command =
        from_python(packet.as_any(), "INVALID_SCHEMA").map_err(|e| command_mapped(py, e))?;
    let inner = model.get().inner.clone();
    let workspace = WorkspaceValue::default().with_sketch((*inner).clone(), true);
    let (result, _created, _report) = command_result(
        py,
        py.detach(|| commands::apply_command(&workspace, &command)),
    )?;
    let result = result.sketch(Some(inner.id())).ok_or_else(|| {
        command_mapped(
            py,
            error(py, "MISSING_SKETCH", "model edit removed its target"),
        )
    })?;
    SketchModel::same_or_new(model, result.clone())
}

/// `getattr(value, "value", value)`: a kind's name, from a string or anything naming one.
fn name_of<'py>(value: &Bound<'py, PyAny>) -> Bound<'py, PyAny> {
    value.getattr("value").unwrap_or_else(|_| value.clone())
}

/// A new sketch with its default plane and domain, or the given ones.
#[pyfunction]
#[pyo3(signature = (sketch_id, *, name = "Sketch", plane = None, domain = None))]
fn create_sketch(
    py: Python<'_>,
    sketch_id: &str,
    name: &str,
    plane: Option<&Bound<'_, PyAny>>,
    domain: Option<&Bound<'_, PyAny>>,
) -> PyResult<SketchModel> {
    let fields = |value: &Bound<'_, PyAny>, names: &[&str]| -> PyResult<Bound<'_, PyDict>> {
        let packet = PyDict::new(py);
        for name in names {
            packet.set_item(name, value.getattr(*name)?)?;
        }
        Ok(packet)
    };
    let plane: Option<Plane> = match plane {
        Some(plane) if !plane.is_none() => Some(
            from_python(
                fields(plane, &["origin", "x_axis", "y_axis"])?.as_any(),
                "INVALID_SCHEMA",
            )
            .map_err(|e| command_mapped(py, e))?,
        ),
        _ => None,
    };
    let domain: Option<Domain> = match domain {
        Some(domain) if !domain.is_none() => Some(
            from_python(
                fields(domain, &["minimum", "maximum"])?.as_any(),
                "INVALID_SCHEMA",
            )
            .map_err(|e| command_mapped(py, e))?,
        ),
        _ => None,
    };
    let model = checked(py, commands::create_sketch(sketch_id, name, plane, domain))?;
    SketchModel::from_inner(py, Arc::new(model))
}

/// The model with a completed drawing intent applied as new sources and an
/// operation combined with the output by `boolean`.
#[pyfunction]
#[pyo3(signature = (model, intent, id_base, *, boolean = None, target_id = None, driving_dimensions = None, linear = false, side = "MIDDLE"))]
fn apply_drawing<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    intent: &Bound<'py, PyAny>,
    id_base: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] boolean: Option<
        &Bound<'py, PyAny>,
    >,
    target_id: Option<&Bound<'py, PyAny>>,
    driving_dimensions: Option<&Bound<'py, PyAny>>,
    linear: bool,
    side: &str,
) -> PyResult<Py<SketchModel>> {
    if !intent.is_instance_of::<DrawingIntent>() {
        return Err(raised(
            &command_class(py),
            "INVALID_INTENT",
            "expected a completed drawing intent",
            &[],
        ));
    }
    let boolean = match boolean {
        Some(boolean) => name_of(boolean),
        None => "UNION".into_bound_py_any(py)?,
    };
    let dimensions = match driving_dimensions {
        Some(value) if value.is_truthy()? => value.clone(),
        _ => PyDict::new(py).into_any(),
    };
    edit(
        model,
        "APPLY_DRAWING",
        &[
            ("intent", intent.call_method0("to_packet")?),
            ("id_base", id_base.clone()),
            ("boolean", boolean),
            (
                "target_id",
                target_id.map_or_else(|| py.None().into_bound(py), |v| v.clone()),
            ),
            ("driving_dimensions", dimensions),
            ("linear", linear.into_bound_py_any(py)?),
            ("side", side.into_bound_py_any(py)?),
        ],
    )
}

#[pyfunction]
fn tape_entries<'py>(model: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyTuple>> {
    let py = model.py();
    let model = model_of(model)?;
    let values = checked(py, sketch::tape::entries(&model.get().inner))?;
    let mut packets = vec![];
    for value in &values {
        let packet = crate::py_sketch_document::packet_object(py, value)?.cast_into::<PyDict>()?;
        packet.set_item("source_ids", PyTuple::new(py, &value.source_ids)?)?;
        packets.push(packet);
    }
    PyTuple::new(py, packets)
}

#[pyfunction]
fn add_constraint<'py>(
    model: &Bound<'py, PyAny>,
    constraint: &Bound<'py, PyAny>,
) -> PyResult<Py<SketchModel>> {
    edit(
        model,
        "ADD_CONSTRAINT",
        &[("constraint", constraint.call_method0("to_packet")?)],
    )
}

#[pyfunction]
fn remove_constraint<'py>(
    model: &Bound<'py, PyAny>,
    constraint_id: &Bound<'py, PyAny>,
) -> PyResult<Py<SketchModel>> {
    edit(
        model,
        "REMOVE_CONSTRAINT",
        &[("constraint_id", constraint_id.clone())],
    )
}

#[pyfunction]
#[pyo3(signature = (model, operation_id, *, kind = None, inputs = None, blend_width = None))]
fn change_operation<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    operation_id: &Bound<'py, PyAny>,
    kind: Option<&Bound<'py, PyAny>>,
    inputs: Option<&Bound<'py, PyAny>>,
    blend_width: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<SketchModel>> {
    let none = || py.None().into_bound(py);
    edit(
        model,
        "CHANGE_OPERATION",
        &[
            ("operation_id", operation_id.clone()),
            ("operation_kind", kind.map_or_else(none, name_of)),
            ("inputs", inputs.map_or_else(none, |v| v.clone())),
            ("blend_width", blend_width.map_or_else(none, |v| v.clone())),
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (model, point, id_base, *, sources = None, restrict_to_output = None, boolean = None))]
fn choose_region<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    point: &Bound<'py, PyAny>,
    id_base: &Bound<'py, PyAny>,
    sources: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] restrict_to_output: Option<
        &Bound<'py, PyAny>,
    >,
    boolean: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<SketchModel>> {
    edit(
        model,
        "CHOOSE_REGION",
        &[
            ("point", point.clone()),
            ("id_base", id_base.clone()),
            (
                "sources",
                sources.map_or_else(|| py.None().into_bound(py), |v| v.clone()),
            ),
            (
                "restrict_to_output",
                match restrict_to_output {
                    Some(value) => value.clone(),
                    None => true.into_bound_py_any(py)?,
                },
            ),
            (
                "boolean",
                boolean.map_or_else(|| py.None().into_bound(py), |v| v.clone()),
            ),
        ],
    )
}

#[pyfunction]
#[pyo3(signature = (model, references, *, translation = None, angle = None, scale = None, scale_axis = None, pivot = None, exact = None))]
#[allow(clippy::too_many_arguments)]
fn transform_sources<'py>(
    py: Python<'py>,
    model: &Bound<'py, PyAny>,
    references: &Bound<'py, PyAny>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] translation: Option<
        &Bound<'py, PyAny>,
    >,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] angle: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] scale: Option<&Bound<'py, PyAny>>,
    // None is a value here: no axis, a uniform scale.
    scale_axis: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] pivot: Option<&Bound<'py, PyAny>>,
    #[pyo3(from_py_with = crate::py_sketch_values::explicit_arg)] exact: Option<&Bound<'py, PyAny>>,
) -> PyResult<Py<SketchModel>> {
    let mut ids = Vec::new();
    for reference in references.try_iter()? {
        let reference = reference?;
        if reference.is_instance_of::<PyString>() {
            ids.push(reference);
            continue;
        }
        let kind = reference.getattr("kind")?;
        if PyTuple::new(py, ["point", "entity"])?.contains(&kind)? {
            ids.push(reference.getattr("id")?);
        } else {
            return Err(raised(
                &command_class(py),
                "INVALID_SELECTION",
                "this transform edits source points and entities",
                &[],
            ));
        }
    }
    let origin = || PyTuple::new(py, [0, 0]).map(|t| t.into_any());
    let mut parameters = vec![
        ("references", PyList::new(py, ids)?.into_any()),
        (
            "translation",
            match translation {
                Some(v) => v.clone(),
                None => origin()?,
            },
        ),
        (
            "angle",
            match angle {
                Some(v) => v.clone(),
                None => 0.0.into_bound_py_any(py)?,
            },
        ),
        (
            "scale",
            match scale {
                Some(v) => v.clone(),
                None => 1.0.into_bound_py_any(py)?,
            },
        ),
        (
            "pivot",
            match pivot {
                Some(v) => v.clone(),
                None => origin()?,
            },
        ),
        (
            "exact",
            match exact {
                Some(v) => v.clone(),
                None => false.into_bound_py_any(py)?,
            },
        ),
    ];
    if let Some(axis) = scale_axis {
        parameters.push(("scale_axis", axis.clone()));
    }
    edit(model, "TRANSFORM_SOURCES", &parameters)
}

/// A disposable model with original closed loose outlines available as profiles.
#[pyfunction]
fn closed_shape_model<'py>(model: &Bound<'py, SketchModel>) -> PyResult<Py<SketchModel>> {
    let py = model.py();
    let inner = model.get().inner.clone();
    let result = checked(py, py.detach(|| sketch::faces::closed_shape_model(&inner)))?;
    SketchModel::same_or_new(model, result)
}

/// Where the drag handle for offsetting curves `sources` stands: `(anchor, normal)`, the middle
/// of the first chosen curve and the unit way a positive distance moves the offset (its right
/// as it runs, a loop's or a circle's outside), or `None` when no source is a curve.
#[pyfunction]
fn offset_curve_frame<'py>(
    model: &Bound<'py, SketchModel>,
    sources: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = model.py();
    let frame = checked(
        py,
        sketch::offsets::curve_frame(&model.get().inner, &sources),
    )?;
    Ok(pythonize::pythonize(py, &frame)?)
}

/// Where the drag handle for offsetting the face `key` of `operation_id` stands: `(anchor,
/// normal)`, the middle of its outline's longest curve and the unit way out of the face there.
#[pyfunction]
fn offset_face_frame<'py>(
    model: &Bound<'py, SketchModel>,
    operation_id: String,
    key: String,
) -> PyResult<Bound<'py, PyAny>> {
    let py = model.py();
    let face = sketch::offsets::FaceRef { operation_id, key };
    let frame = checked(py, sketch::offsets::face_frame(&model.get().inner, &face))?;
    Ok(pythonize::pythonize(py, &frame)?)
}

/// Where the drag handle for offsetting vertices `points` stands: `(anchor, direction)`, the
/// first chosen vertex that ends a line or arc and the unit way along that curve, or `None`.
#[pyfunction]
fn offset_vertex_frame<'py>(
    model: &Bound<'py, SketchModel>,
    points: Vec<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = model.py();
    let frame = checked(
        py,
        sketch::offsets::vertex_frame(&model.get().inner, &points),
    )?;
    Ok(pythonize::pythonize(py, &frame)?)
}

/// The model itself when it can be published: valid sources, saved
/// constraints that hold, and every operation compiling.
#[pyfunction]
fn validate_model<'py>(model: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = model.py();
    let value = model
        .cast::<SketchModel>()
        .map_err(|_| pyo3::exceptions::PyAttributeError::new_err("expected a sketch model"))?;
    let inner = &value.get().inner;
    checked(py, document::validate_model(inner))?;
    checked(
        py,
        sketch::solver::validate_saved_constraints(&inner.document, &inner.constraints),
    )?;
    checked(py, commands::compile_every_operation(inner))?;
    Ok(model.clone())
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CommandPreview>()?;
    module.add_class::<Eas3lSession>()?;
    module.add_function(wrap_pyfunction!(create_sketch, module)?)?;
    module.add_function(wrap_pyfunction!(apply_drawing, module)?)?;
    module.add_function(wrap_pyfunction!(tape_entries, module)?)?;
    module.add_function(wrap_pyfunction!(add_constraint, module)?)?;
    module.add_function(wrap_pyfunction!(remove_constraint, module)?)?;
    module.add_function(wrap_pyfunction!(change_operation, module)?)?;
    module.add_function(wrap_pyfunction!(choose_region, module)?)?;
    module.add_function(wrap_pyfunction!(transform_sources, module)?)?;
    module.add_function(wrap_pyfunction!(validate_model, module)?)?;
    module.add_function(wrap_pyfunction!(closed_shape_model, module)?)?;
    module.add_function(wrap_pyfunction!(offset_curve_frame, module)?)?;
    module.add_function(wrap_pyfunction!(offset_face_frame, module)?)?;
    module.add_function(wrap_pyfunction!(offset_vertex_frame, module)?)?;
    Ok(())
}
