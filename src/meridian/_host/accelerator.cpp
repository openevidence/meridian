// CPU accelerator. The NumPy/Numba execution path remains available when
// the compiler, binary, or requested array layout is not available.
#include "array.hpp"
#include "linear.hpp"
#include "proposals.hpp"
#include "query.hpp"
#include "locate.hpp"
#include "metric.hpp"
#include "direct.hpp"
#include "field.hpp"
#include "fourier.hpp"
#include "order.hpp"
#include "moves.hpp"
#include "edges.hpp"
#include "anneal.hpp"
#include "ranks.hpp"
#include "descent.hpp"
#include "targets.hpp"
#include "graph.hpp"
#include "search.hpp"
#include "places.hpp"
#include "rows.hpp"
#include "spatial.hpp"
#include "volume.hpp"
#include "local.hpp"
#include "charts.hpp"
#include "contrast.hpp"
#include "paths.hpp"

namespace meridian {
struct Released {
    PyThreadState *thread = PyEval_SaveThread();
    ~Released() { PyEval_RestoreThread(thread); }
};

static bool execute(Name name, const Call& args) {
    if (rows::execute(name, args)) return true;
    if (places::execute(name, args)) return true;
    if (search::execute(name, args)) return true;
    if (graph::execute(name, args)) return true;
    if (targets::execute(name, args)) return true;
    if (ranks::execute(name, args)) return true;
    if (descent::execute(name, args)) return true;
    if (anneal::execute(name, args)) return true;
    if (edges::execute(name, args)) return true;
    if (moves::execute(name, args)) return true;
    if (order::execute(name, args)) return true;
    if (fourier::execute(name, args)) return true;
    if (field::execute(name, args)) return true;
    if (direct::execute(name, args)) return true;
    if (metric::execute(name, args)) return true;
    if (query::execute(name, args)) return true;
    if (locate::execute(name, args)) return true;
    if (proposals::execute(name, args)) return true;
    if (spatial::execute(name, args)) return true;
    if (volume::execute(name, args)) return true;
    if (local::execute(name, args)) return true;
    if (charts::execute(name, args)) return true;
    if (contrast::execute(name, args)) return true;
    if (paths::execute(name, args)) return true;
    return linear(name, args);
}

static PyObject* run(PyObject*, PyObject* values) {
    const char* name;
    int workers;
    PyObject *buffers, *scalars;
    if (!PyArg_ParseTuple(values,"sOOi",&name,&buffers,&scalars,&workers)) return nullptr;
    try {
        Call args(buffers,scalars,workers);
        bool done;
        {
            Released released;
            done = execute(name, args);
        }
        return PyBool_FromLong(done);
    } catch(const Layout&) {
        Py_RETURN_FALSE;
    } catch(const std::bad_alloc&) {
        return PyErr_NoMemory();
    } catch(const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError,e.what());
        return nullptr;
    }
}
static PyMethodDef methods[] = {
    {"run",run,METH_VARARGS,"Run a CPU array kernel or return False for an unsupported layout."},
    {nullptr,nullptr,0,nullptr}
};
static PyModuleDef definition = {PyModuleDef_HEAD_INIT,"_accelerator",nullptr,-1,methods,nullptr,nullptr,nullptr,nullptr};
} // namespace meridian

PyMODINIT_FUNC PyInit__accelerator() { return PyModule_Create(&meridian::definition); }
