use pyo3::prelude::*;

use crate::constants::SZ_MSG;

mod bp;
mod constants;
mod greedy;
mod greedy_l2;
mod llo;
mod py_bp;
mod py_greedy;
mod py_greedy_l2;
mod py_prob_bp;
mod py_ineq_bp;
mod rhs;
mod util;

#[pyfunction]
fn get_sz_msg() -> usize {
    SZ_MSG
}

#[pymodule(gil_used = false)]
fn hint_solver(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<py_bp::PyBP>()?;
    m.add_class::<py_prob_bp::PyProbBP>()?;
    m.add_class::<py_ineq_bp::PyIneqBP>()?;
    m.add_class::<py_greedy::PyGreedy>()?;
    m.add_class::<py_greedy_l2::PyGreedyL2>()?;
    m.add_function(wrap_pyfunction!(get_sz_msg, m)?)?;
    Ok(())
}
