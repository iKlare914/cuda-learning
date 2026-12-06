#include <utils.hpp>
#include <cstdlib>
#include <cstdio>
#include <cassert>
#include <cute/tensor.hpp>

using namespace cute;

int main() {
    printDeviceProps();
    ArithmeticTupleIterator cite_it = make_inttuple_iter(make_coord(make_coord(0, 0), 0));
    Tensor a = make_tensor(cite_it,
                           make_shape(make_shape(4, 5), 5),
                           make_stride(make_stride(E<0,0>{}, E<0,1>{}), E<1>{}));
    print_tensor(a);
}