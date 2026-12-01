#if defined(_USE_BIG_SITE) && defined(_USE_SG) && defined(_USE_COMPLEX)

#include "block2.hpp"
#include <gtest/gtest.h>

using namespace block2;

class TestSGFBigSite : public ::testing::Test {
  protected:
    using S = SGF;
    using FL = complex<double>;
    using ME = MovingEnvironment<S, FL, FL>;
    using Ham = HamiltonianQCBigSite<S, FL>;
    static constexpr int n = 8, n_inactive = 2, n_active = 4,
                         n_external = 2, n_elec = 4;
    const S vacuum = S(0), target = S(n_elec, 0);
    const vector<ubond_t> bond_dims = {32};

    void SetUp() override {
        Random::rand_seed(1234);
        frame_<double>() =
            make_shared<DataFrame<double>>(1 << 22, 1 << 26, "node-sgf-big-site");
        frame_<double>()->use_main_stack = false;
        threading_() = make_shared<Threading>();
        threading_()->seq_type = SeqTypes::None;
    }
    void TearDown() override { frame_<double>() = nullptr; }

    shared_ptr<Ham> hamiltonian(const shared_ptr<FCIDUMP<FL>> &fd) {
        vector<S::pg_t> sym(n, 0);
        auto rule =
            make_shared<NoTransposeRule<S, FL>>(make_shared<RuleQC<S, FL>>());
        auto site =
            make_shared<SCIFockBigSite<S, FL>>(n, n_external, true, fd, sym);
        auto right = make_shared<SimplifiedBigSite<S, FL>>(site, rule);
        return make_shared<Ham>(vacuum, n, sym, fd, nullptr, right);
    }
    shared_ptr<MPO<S, FL>> qc_mpo(const shared_ptr<Ham> &ham,
                                 const string &tag) {
        auto rule =
            make_shared<NoTransposeRule<S, FL>>(make_shared<RuleQC<S, FL>>());
        return make_shared<SimplifiedMPO<S, FL>>(
            make_shared<MPOQC<S, FL>>(ham, QCTypes::NC, tag), rule, true, true,
            OpNamesSet({OpNames::R, OpNames::RD}));
    }
    void initialize(const shared_ptr<MPS<S, FL>> &mps,
                    const shared_ptr<MPSInfo<S>> &info, const string &tag) {
        info->tag = tag;
        info->set_bond_dimension(bond_dims[0]);
        mps->initialize(info);
        mps->random_canonicalize();
        mps->save_mutable();
        mps->deallocate();
        info->save_mutable();
        info->deallocate_mutable();
    }
};

TEST_F(TestSGFBigSite, StateAveragedMRCIAndStateSpecificNEVPT2) {
    vector<vector<FL>> factors(4, vector<FL>(n * n));
    for (int k = 0; k < 4; k++)
        for (int p = 0; p < n; p++)
            for (int q = 0; q <= p; q++) {
                const double x = (p + 1) * (q + 2) * (k + 3);
                const FL value = 0.07 * FL(sin(x), p == q ? 0 : cos(x - k));
                factors[k][p * n + q] = value;
                factors[k][q * n + p] = conj(value);
            }
    vector<FL> h1e = factors[0], h2e(n * n * n * n);
    const vector<double> diagonal = {-4, -3, -1.4, -0.8, 0.3, 0.9, 2.1, 3.2};
    for (int p = 0; p < n; p++)
        h1e[p * n + p] += diagonal[p];
    for (int pq = 0; pq < n * n; pq++)
        for (int rs = 0; rs < n * n; rs++)
            for (int k = 1; k < 4; k++)
                h2e[pq * n * n + rs] += factors[k][pq] * factors[k][rs];
    auto fd = make_shared<FCIDUMP<FL>>();
    fd->initialize_su2(n, n_elec, 0, 1, 0, h1e.data(), h1e.size(), h2e.data(),
                       h2e.size());
    auto ham = hamiltonian(fd);
    auto physical = qc_mpo(ham, "PHYSICAL");
    const int ns = ham->n_sites;
    {
        auto info = make_shared<MultiMPSInfo<S>>(ns, vacuum, vector<S>{target},
                                                ham->basis);
        auto mps = make_shared<MultiMPS<S, FL>>(ns, 0, 2, 2);
        initialize(mps, info, "MRCI");
        auto me = make_shared<ME>(physical, mps, mps, "SA");
        me->init_environments(false);
        DMRGBigSite<S, FL, FL> dmrg(me, bond_dims, {1E-6, 1E-7, 0});
        dmrg.iprint = 0;
        dmrg.noise_type = NoiseTypes::ReducedPerturbative;
        dmrg.davidson_conv_thrds = {1E-14, 1E-16, 1E-20};
        dmrg.solve(8, true, 0);
        // Independent diagonalization in the four-electron determinant basis.
        EXPECT_NEAR(dmrg.energies.back()[0], -9.493618473498500, 1E-9);
        EXPECT_NEAR(dmrg.energies.back()[1], -8.294793509903434, 1E-9);
    }
    // The external spinors occupy one MPS site.
    auto cas_info = make_shared<NEVPTMPSInfo<S>>(ns, n_inactive, 1, 0, 0,
                                               vacuum, target, ham->basis);
    auto reference = make_shared<MPS<S, FL>>(ns, 0, 1);
    initialize(reference, cas_info, "CAS");
    auto cas_me = make_shared<ME>(physical, reference, reference, "CAS");
    cas_me->init_environments(false);
    DMRGBigSite<S, FL, FL> cas(cas_me, bond_dims, {0});
    cas.iprint = 0;
    const auto e_ref = cas.solve(8, true, 0);
    EXPECT_NEAR(e_ref, -9.478160752326444, 1E-9);

    auto pmpo = make_shared<SimplifiedMPO<S, FL>>(
        make_shared<PDM1MPOQC<S, FL>>(ham), make_shared<RuleQC<S, FL>>(), true,
        true, OpNamesSet({OpNames::R, OpNames::RD}));
    auto pme = make_shared<ME>(pmpo, reference, reference, "1PDM");
    pme->init_environments(false);
    Expect<S, FL, FL, FL> expect(pme, bond_dims[0], bond_dims[0]);
    expect.solve(true, reference->center == 0);
    GMatrix<FL> pdm = expect.get_1pdm(n);
    vector<FL> active(n_active * n_active);
    for (int p = 0; p < n_active; p++)
        for (int q = 0; q < n_active; q++)
            active[p * n_active + q] = pdm(n_inactive + p, n_inactive + q);
    pdm.deallocate();

    auto dyall = qc_mpo(hamiltonian(make_shared<GeneralDyallFCIDUMP<FL>>(
                            fd, n_inactive, n_external,
                            GMatrix<FL>(active.data(), n_active, n_active))),
                       "DYALL");
    dyall->const_e -= e_ref;
    auto lhs = dyall * FL(-1);
    // Independent resolvent in each (inactive holes, external particles) sector.
    const double corrections[3][3] = {
        {0, -0.007070265577403818, -1.166398461481087E-5},
        {-0.004724392074729663, -0.003683292420034225, -9.9320188670508E-5},
        {-1.558486251733799E-5, -2.379136670006003E-5, -1.789974484068678E-5}};
    for (int h = 0; h <= 2; h++)
        for (int p = 0; p <= 2; p++) {
            if (h == 0 && p == 0)
                continue;
            SCOPED_TRACE(::testing::Message()
                         << "holes " << h << " particles " << p);
            auto info = make_shared<NEVPTMPSInfo<S>>(
                ns, n_inactive, 1, h, p, vacuum, target, ham->basis);
            auto response = make_shared<MPS<S, FL>>(ns, reference->center, 1);
            initialize(response, info, "RESPONSE");
            auto lme = make_shared<ME>(lhs, response, response, "LHS");
            auto rme = make_shared<ME>(physical, response, reference, "RHS");
            lme->init_environments(false);
            rme->init_environments(false);
            LinearBigSite<S, FL, FL> linear(lme, rme, nullptr, bond_dims,
                                            bond_dims, {0});
            linear.iprint = 0;
            linear.linear_conv_thrds = {1E-24};
            const auto correction = linear.solve(8, reference->center == 0, 0);
            EXPECT_NEAR(correction.real(), corrections[h][p], 1E-10);
            EXPECT_NEAR(correction.imag(), 0.0, 1E-10);
        }
}

#endif
