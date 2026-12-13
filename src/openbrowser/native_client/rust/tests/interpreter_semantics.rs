//! Targeted semantics beyond the CPython vector file.

use openbrowser_native_client::interp::{py_repr, ExecError, Interp};

fn run(source: &str) -> Interp {
    let mut interp = Interp::new();
    interp.run_module(source, "<test>").expect("module runs");
    interp
}

#[test]
fn subscript_assignment_in_a_function_mutates_without_creating_a_local() {
    let interp = run("d = {}\ndef f():\n    d['a'] = 1\nf()\n");
    let value = interp.lookup("d").expect("d");
    assert_eq!(py_repr(&value), "{'a': 1}");
}

#[test]
fn boolean_operators_and_ifexp_are_lazy() {
    let interp = run("a = 0 and (1 / 0)\nb = 1 or (1 / 0)\nc = (1 if True else 1 / 0)\n");
    assert_eq!(py_repr(&interp.lookup("a").unwrap()), "0");
    assert_eq!(py_repr(&interp.lookup("b").unwrap()), "1");
    assert_eq!(py_repr(&interp.lookup("c").unwrap()), "1");
}

#[test]
fn empty_tuple_and_container_truthiness() {
    let interp = run("t = ()\nflag = not ([] or {} or '' or 0 or None)\n");
    assert_eq!(py_repr(&interp.lookup("t").unwrap()), "()");
    assert_eq!(py_repr(&interp.lookup("flag").unwrap()), "True");
}

#[test]
fn slices_match_python_for_strings_lists_and_steps() {
    let interp = run("s = 'abcdef'\na = s[:3]\nb = s[2:]\nc = s[::2]\nd = s[::-1]\ne = s[-4:-1]\nf = [1, 2, 3, 4, 5]\ng = f[1:4]\nh = f[::-2]\nt = (1, 2, 3, 4)[1:3]\n");
    assert_eq!(py_repr(&interp.lookup("a").unwrap()), "'abc'");
    assert_eq!(py_repr(&interp.lookup("b").unwrap()), "'cdef'");
    assert_eq!(py_repr(&interp.lookup("c").unwrap()), "'ace'");
    assert_eq!(py_repr(&interp.lookup("d").unwrap()), "'fedcba'");
    assert_eq!(py_repr(&interp.lookup("e").unwrap()), "'cde'");
    assert_eq!(py_repr(&interp.lookup("g").unwrap()), "[2, 3, 4]");
    assert_eq!(py_repr(&interp.lookup("h").unwrap()), "[5, 3, 1]");
    assert_eq!(py_repr(&interp.lookup("t").unwrap()), "(2, 3)");
    let mut interp = Interp::new();
    let error = interp.eval_source("'abc'[::0]").unwrap_err();
    match error {
        ExecError::Py(error) => assert_eq!(error.class, "ValueError"),
        ExecError::Unsupported(reason) => panic!("unexpected unsupported: {reason}"),
    }
}

#[test]
fn path_read_and_write_round_trip() {
    let path = std::env::temp_dir().join(format!(
        "openbrowser-path-semantics-{}-{}.txt",
        std::process::id(),
        line!()
    ));
    let _ = std::fs::remove_file(&path);
    let path_text = path.to_string_lossy().to_string();
    let source = format!(
        "written = Path({path_text:?}).write_text('alpha\\nbeta')\ntext = Path({path_text:?}).read_text()\n"
    );
    let interp = run(&source);
    assert_eq!(py_repr(&interp.lookup("written").unwrap()), "10");
    assert_eq!(py_repr(&interp.lookup("text").unwrap()), "'alpha\\nbeta'");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "alpha\nbeta");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_write_read_round_trip_and_time_import() {
    let path = std::env::temp_dir().join(format!(
        "openbrowser-open-semantics-{}-{}.txt",
        std::process::id(),
        line!()
    ));
    let _ = std::fs::remove_file(&path);
    let path_text = path.to_string_lossy().to_string();
    let source = format!(
        "written = open({path_text:?}, 'w').write('alpha beta')\ntext = open({path_text:?}).read()\nstamp = __import__('time').time()\n"
    );
    let interp = run(&source);
    assert_eq!(py_repr(&interp.lookup("written").unwrap()), "10");
    assert_eq!(py_repr(&interp.lookup("text").unwrap()), "'alpha beta'");
    assert!(
        matches!(interp.lookup("stamp").unwrap(), openbrowser_native_client::interp::Value::Float(value) if value > 0.0)
    );
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "alpha beta");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn int_converts_strings_numbers_and_invalid_literals() {
    let interp = run("a = int('42')\nb = int(3.9)\nc = int()\nd = int(True)\n");
    assert_eq!(py_repr(&interp.lookup("a").unwrap()), "42");
    assert_eq!(py_repr(&interp.lookup("b").unwrap()), "3");
    assert_eq!(py_repr(&interp.lookup("c").unwrap()), "0");
    assert_eq!(py_repr(&interp.lookup("d").unwrap()), "1");
    let mut interp = Interp::new();
    let error = interp.eval_source("int('nope')").unwrap_err();
    match error {
        ExecError::Py(error) => assert_eq!(error.class, "ValueError"),
        ExecError::Unsupported(reason) => panic!("unexpected unsupported: {reason}"),
    }
}

#[test]
fn arity_and_keyword_errors_are_type_errors() {
    let mut interp = Interp::new();
    let error = interp.eval_source("len()").unwrap_err();
    match error {
        ExecError::Py(error) => assert_eq!(error.class, "TypeError"),
        ExecError::Unsupported(reason) => panic!("unexpected unsupported: {reason}"),
    }
    let mut interp = Interp::new();
    let error = interp.eval_source("round(1, x=2)").unwrap_err();
    assert!(matches!(error, ExecError::Unsupported(_)));
}

#[test]
fn no_local_creation_from_subscript_target() {
    let interp = run("def f():\n    missing['k'] = 1\ntry:\n    f()\nexcept NameError as error:\n    message = str(error)\n");
    assert_eq!(
        py_repr(&interp.lookup("message").unwrap()),
        "\"name 'missing' is not defined\""
    );
}

#[test]
fn bare_raise_outside_handler_errors() {
    let mut interp = Interp::new();
    let error = interp.run_module("raise\n", "<test>").unwrap_err();
    match error {
        ExecError::Py(error) => assert_eq!(error.class, "RuntimeError"),
        ExecError::Unsupported(reason) => panic!("unexpected unsupported: {reason}"),
    }
}
