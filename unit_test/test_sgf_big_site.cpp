#if defined(_USE_BIG_SITE) && defined(_USE_SG) && defined(_USE_COMPLEX)

#include "block2_core.hpp"
#include "block2_big_site.hpp"
#include <gtest/gtest.h>

using namespace block2;

class TestSGFBigSite : public ::testing::Test {
  protected:
    void SetUp() override {
        frame_<double>() =
            make_shared<DataFrame<double>>(1 << 20, 1 << 24, "node-sgf-big-site");
        frame_<double>()->use_main_stack = false;
    }
    void TearDown() override { frame_<double>() = nullptr; }
};

TEST_F(TestSGFBigSite, CoreAndExternalOperators) {
    using S = SGF;
    using FL = complex<double>;
    const int n = 7, n_core = 3, n_external = 3;
    const S vacuum(0);
    const vector<S::pg_t> orb_sym(n, 0);
    vector<FL> h1e(n * n), h2e(n * n * n * n);
    const FL hopping(0.2, 0.3), coupling(0.04, 0.06);
    for (int p = 0; p < n; p++)
        h1e[p * n + p] = p + 1;
    h1e[1] = hopping;
    h1e[n] = conj(hopping);
    const auto eri = [&](int p, int q, int r, int s) -> FL & {
        return h2e[((p * n + q) * n + r) * n + s];
    };
    eri(0, 0, 1, 1) = eri(1, 1, 0, 0) = 0.4;
    eri(3, 3, 0, 0) = eri(0, 0, 3, 3) = 0.25;
    eri(3, 0, 1, 1) = eri(1, 1, 3, 0) = coupling;
    eri(0, 3, 1, 1) = eri(1, 1, 0, 3) = conj(coupling);

    auto fd = make_shared<FCIDUMP<FL>>();
    fd->initialize_su2(n, 4, 0, 1, 0, h1e.data(), h1e.size(), h2e.data(),
                       h2e.size());
    auto left = make_shared<SCIFockBigSite<S, FL>>(n, n_core, false, fd, orb_sym);
    auto right =
        make_shared<SCIFockBigSite<S, FL>>(n, n_external, true, fd, orb_sym);
    auto ham = make_shared<HamiltonianQCBigSite<S, FL>>(
        vacuum, n, orb_sym, fd, left, right);
    ASSERT_EQ(ham->n_sites, 3);
    ASSERT_EQ(left->basis->n, 3);
    ASSERT_EQ(right->basis->n, 3);
    for (int k = 0; k < 3; k++) {
        EXPECT_EQ(left->basis->quanta[k].n(), k + 1);
        EXPECT_EQ(right->basis->quanta[k].n(), k);
        EXPECT_EQ(left->basis->n_states[k], k == 2 ? 1 : 3);
        EXPECT_EQ(right->basis->n_states[k], k == 0 ? 1 : 3);
    }

    const auto dense_block = [&](int site, OpNames name, SiteIndex index,
                                 int delta, int ket) {
        auto op = make_shared<OpElement<S, FL>>(name, index, S(delta, 0));
        unordered_map<shared_ptr<OpExpr<S>>, shared_ptr<SparseMatrix<S, FL>>> ops{
            {op, nullptr}};
        ham->get_site_ops(site, ops);
        const auto matrix =
            dynamic_pointer_cast<CSRSparseMatrix<S, FL>>(ops.at(op));
        const auto &block = (*matrix)[S(ket, 0)];
        vector<FL> data(block.size());
        block.to_dense(GMatrix<FL>(data.data(), block.m, block.n));
        return data;
    };

    EXPECT_NEAR(abs(dense_block(0, OpNames::H, SiteIndex(), 0, 3).at(0) - 6.4),
                0, 1E-12);
    const auto hole_h = dense_block(0, OpNames::H, SiteIndex(), 0, 2);
    EXPECT_NEAR(abs(hole_h.at(0) - 5.0), 0, 1E-12);
    EXPECT_NEAR(abs(hole_h.at(1) + conj(hopping)), 0, 1E-12);
    const auto core_r = dense_block(0, OpNames::R, SiteIndex(uint16_t(3)), -1, 3);
    const auto core_q = dense_block(0, OpNames::Q, SiteIndex(3, 3), 0, 3);
    EXPECT_NEAR(abs(core_r.at(0) - coupling), 0, 1E-12);
    EXPECT_NEAR(abs(core_q.at(0) - 0.25), 0, 1E-12);
    EXPECT_NEAR(abs(dense_block(2, OpNames::H, SiteIndex(), 0, 2).at(0) - 11.0),
                0, 1E-12);
}

#endif
