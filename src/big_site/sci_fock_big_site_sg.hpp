/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version. See <https://www.gnu.org/licenses/>.
 *
 * Native storage follows csf_big_site.hpp; spinor matrix elements use
 * unantisymmetrized complex chemists' integrals and a colex pair basis.
 */

#pragma once

#include "../core/symmetry.hpp"
#include "sci_fock_big_site.hpp"
#include "../core/csr_sparse_matrix.hpp"
#include "../core/integral.hpp"
#include <array>
#include <map>
#include <sstream>

namespace block2 {

template <typename S, typename FL>
struct SCIFockBigSite<S, FL, typename enable_if<is_same<S, SGF>::value>::type>
    : BigSite<S, FL> {
  private:
    // The same colex basis labels particles on the right and holes on the left.
    struct SCIFockSpace {
        const uint32_t n_spinors;

        explicit SCIFockSpace(uint32_t n_spinors) : n_spinors(n_spinors) {
            if (n_spinors == 0 || n_spinors > 4096)
                throw std::invalid_argument(
                    "SCIFockSpace requires 1..4096 spinors (SiteIndex capacity)");
            if (n_pairs() > std::numeric_limits<ubond_t>::max() ||
                n_spinors > std::numeric_limits<ubond_t>::max())
                throw std::overflow_error(
                    "SCIFockSpace sector exceeds ubond_t; use LARGE_BOND");
            if (dimension() > uint64_t(std::numeric_limits<total_bond_t>::max()))
                throw std::overflow_error("SCIFockSpace total basis overflow");
        }

        uint64_t n_pairs() const {
            return uint64_t(n_spinors) * (n_spinors - 1) / 2;
        }
        uint64_t dimension() const { return 1 + n_spinors + n_pairs(); }
        uint64_t sector_dimension(int n) const {
            if (n < 0 || n > 2)
                throw std::invalid_argument("SCIFockSpace sector must be 0/1/2");
            return n == 0 ? 1 : n == 1 ? n_spinors : n_pairs();
        }
        static uint64_t pair_index(uint32_t a, uint32_t b) {
            if (a >= b)
                throw std::invalid_argument("SCIFockSpace expects a < b");
            return uint64_t(b) * (b - 1) / 2 + a;
        }
        std::array<uint32_t, 2> pair(uint64_t index) const {
            if (index >= n_pairs())
                throw std::out_of_range("SCIFockSpace pair index");
            uint32_t b = uint32_t((1 + std::sqrt(1.0 + 8.0 * index)) / 2);
            while (uint64_t(b) * (b - 1) / 2 > index)
                --b;
            while (uint64_t(b + 1) * b / 2 <= index)
                ++b;
            return {{uint32_t(index - uint64_t(b) * (b - 1) / 2), b}};
        }

        // Apply a complete primitive word before projecting its final state.
        int apply_word(int n, uint64_t index, const uint32_t *sites,
                       const bool *creation, int length, int &new_n,
                       uint64_t &new_index) const {
            if (length < 0 || length > 4 || index >= sector_dimension(n))
                throw std::invalid_argument("Invalid SCIFockSpace word/state");
            for (int k = 0; k < length; ++k)
                if (sites[k] >= n_spinors)
                    throw std::out_of_range("SCIFockSpace word site");
            std::array<uint32_t, 6> occupied;
            if (n == 1)
                occupied[0] = uint32_t(index);
            else if (n == 2) {
                const auto ab = pair(index);
                occupied[0] = ab[0], occupied[1] = ab[1];
            }
            int sign = 1;
            for (int k = length - 1; k >= 0; --k) {
                int pos = int(std::lower_bound(occupied.begin(), occupied.begin() + n,
                                               sites[k]) - occupied.begin());
                const bool present = pos < n && occupied[pos] == sites[k];
                if (present == creation[k])
                    return 0;
                if (pos & 1)
                    sign = -sign;
                if (creation[k]) {
                    std::move_backward(occupied.begin() + pos, occupied.begin() + n,
                                       occupied.begin() + n + 1);
                    occupied[pos] = sites[k];
                    ++n;
                } else {
                    std::move(occupied.begin() + pos + 1, occupied.begin() + n,
                              occupied.begin() + pos);
                    --n;
                }
            }
            if (n > 2)
                return 0;
            new_n = n;
            new_index = n == 0 ? 0 : n == 1 ? occupied[0]
                          : pair_index(occupied[0], occupied[1]);
            return sign;
        }
    };

  public:
    typedef typename GMatrix<FL>::FP FP;
    typedef OpElement<S, FL> Operator;
    typedef std::unordered_map<std::shared_ptr<OpExpr<S>>,
                               std::shared_ptr<SparseMatrix<S, FL>>> OpMap;

    SCIFockBigSite(int n_orbs_total, int n_orbs_block, bool is_right,
                   const std::shared_ptr<FCIDUMP<FL>> &fcidump,
                   const std::vector<typename S::pg_t> &orb_sym,
                   int max_electrons = 2,
                   uint64_t max_operator_bytes = uint64_t(1) << 30)
        : BigSite<S, FL>(n_orbs_block), space_(n_orbs_block), fcidump_(fcidump),
          is_right_(is_right), offset_(is_right ? n_orbs_total - n_orbs_block : 0),
          max_operator_bytes_(max_operator_bytes) {
        if (max_electrons != 2)
            throw std::invalid_argument(
                "SCIFockBigSite requires a 0/1/2-particle or hole space");
        if (n_orbs_total < n_orbs_block || n_orbs_total > 4096 ||
            !fcidump || fcidump->n_sites() != n_orbs_total || fcidump->uhf)
            throw std::invalid_argument(
                "SCIFockBigSite integral/layout or SiteIndex capacity mismatch");
        if (orb_sym.size() != size_t(n_orbs_total) ||
            std::any_of(orb_sym.begin(), orb_sym.end(),
                        [](typename S::pg_t q) { return q != 0; }))
            throw std::invalid_argument("SCIFockBigSite requires full C1 labels");
        if (max_operator_bytes == 0)
            throw std::invalid_argument("SCIFockBigSite needs an operator budget");
        if (!is_right_)
            initialize_hole_hamiltonian();
        initialize_basis_and_op_infos();
    }

    void get_site_ops(uint16_t m, OpMap &requested) const override {
        // A left BigSite may fold several orbitals before the right endpoint.
        if (is_right_ ? m > offset_ : m != 0)
            throw std::invalid_argument("SCIFockBigSite must be at an endpoint");
        // Validate the whole batch before constructing or caching any matrix.
        for (const auto &p : requested) {
            auto op = std::dynamic_pointer_cast<Operator>(p.first);
            if (!op)
                throw std::invalid_argument("SCIFockBigSite expects OpElement");
            validate_operator(*op);
        }
        prune_deallocated_operators();
        for (auto &p : requested) {
            const auto op = std::static_pointer_cast<Operator>(p.first);
            auto old = cache_.find(p.first);
            if (old != cache_.end()) {
                p.second = old->second.first;
                continue;
            }
            uint64_t bytes = 0;
            p.second = build_operator(*op, bytes);
            cache_[p.first] = {p.second, bytes};
            operator_bytes_ += bytes;
        }
    }

  private:
    SCIFockSpace space_;
    std::shared_ptr<FCIDUMP<FL>> fcidump_;
    const bool is_right_;
    const int offset_;
    const uint64_t max_operator_bytes_;
    std::vector<FL> hole_h1e_;
    FL full_energy_ = 0;
    mutable uint64_t operator_bytes_ = 0;
    mutable std::unordered_map<
        std::shared_ptr<OpExpr<S>>,
        std::pair<std::shared_ptr<SparseMatrix<S, FL>>, uint64_t>> cache_;

    void prune_deallocated_operators() const {
        for (auto p = cache_.begin(); p != cache_.end();) {
            auto csr = std::static_pointer_cast<CSRSparseMatrix<S, FL>>(
                p->second.first);
            if (csr->csr_data.size() != size_t(csr->info->n)) {
                operator_bytes_ -= p->second.second;
                p = cache_.erase(p);
            } else
                ++p;
        }
    }

    void initialize_basis_and_op_infos() {
        this->basis = std::make_shared<StateInfo<S>>();
        this->basis->allocate(space_.n_pairs() == 0 ? 2 : 3);
        for (int k = 0; k < this->basis->n; ++k) {
            const int n = is_right_ ? k : this->basis->n - 1 - k;
            const int n_elec = is_right_ ? n : int(space_.n_spinors) - n;
            this->basis->quanta[k] = S(n_elec, 0);
            this->basis->n_states[k] = ubond_t(space_.sector_dimension(n));
        }
        this->basis->n_states_total = total_bond_t(space_.dimension());
        auto alloc = std::make_shared<VectorAllocator<uint32_t>>();
        std::map<S, std::shared_ptr<SparseMatrixInfo<S>>> infos;
        for (int dn = -2; dn <= 2; ++dn) {
            auto info = std::make_shared<SparseMatrixInfo<S>>(alloc);
            S q(dn, 0);
            info->initialize(*this->basis, *this->basis, q, q.is_fermion());
            infos[q] = info;
        }
        this->op_infos.assign(infos.begin(), infos.end());
    }

    void validate_operator(const Operator &op) const {
        if (!std::isfinite(std::abs(op.factor)))
            throw std::invalid_argument("SCIFockBigSite nonfinite expression factor");
        int size = 0, dn = 0;
        bool local = true;
        switch (op.name) {
        case OpNames::I: case OpNames::H: break;
        case OpNames::C: size = 1; dn = 1; break;
        case OpNames::D: size = 1; dn = -1; break;
        case OpNames::R: size = 1; dn = -1; local = false; break;
        case OpNames::RD: size = 1; dn = 1; local = false; break;
        case OpNames::A: size = 2; dn = 2; break;
        case OpNames::AD: size = 2; dn = -2; break;
        case OpNames::P: size = 2; dn = -2; local = false; break;
        case OpNames::PD: size = 2; dn = 2; local = false; break;
        case OpNames::Q: size = 2; local = false; break;
        case OpNames::B: case OpNames::BD: size = 2; break;
        case OpNames::N: size = 1; break;
        case OpNames::NN: size = 2; break;
        default: {
            std::ostringstream msg;
            msg << "SCIFockBigSite unsupported operator " << op.name << ' '
                << op.site_index << " delta=" << op.q_label;
            throw std::invalid_argument(msg.str());
        }
        }
        if (op.site_index.size() != size || op.site_index.spin_size() != 0 ||
            op.q_label != S(dn, 0))
            throw std::invalid_argument(
                "SCIFockBigSite operator indices/quantum label mismatch");
        for (int i = 0; i < size; ++i)
            if (op.site_index[i] >= fcidump_->n_sites() ||
                (local && (op.site_index[i] < offset_ ||
                           op.site_index[i] >= offset_ + space_.n_spinors)))
                throw std::out_of_range("SCIFockBigSite operator orbital");
    }

    // Normal-order the local Hamiltonian relative to the filled core.
    void initialize_hole_hamiltonian() {
        const uint32_t n = space_.n_spinors;
        hole_h1e_.resize(size_t(n) * n);
        for (uint32_t a = 0; a < n; ++a)
            for (uint32_t b = 0; b < n; ++b) {
                FL contraction = 0;
                for (uint32_t i = 0; i < n; ++i)
                    contraction += fcidump_->v(b, a, i, i) -
                                   fcidump_->v(b, i, i, a);
                hole_h1e_[size_t(a) * n + b] = -fcidump_->t(b, a) - contraction;
                if (a == b)
                    full_energy_ += fcidump_->t(a, a) + FP(0.5) * contraction;
            }
    }

    FL h(uint32_t a, uint32_t b) const {
        if (!is_right_)
            return hole_h1e_[size_t(a) * space_.n_spinors + b];
        return fcidump_->t(uint16_t(offset_ + a), uint16_t(offset_ + b));
    }
    FL h2(uint32_t a, uint32_t b, uint32_t c, uint32_t d) const {
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        const uint16_t cc = uint16_t(offset_ + c), dd = uint16_t(offset_ + d);
        FL value = is_right_
                       ? fcidump_->v(aa, cc, bb, dd) - fcidump_->v(aa, dd, bb, cc)
                       : fcidump_->v(cc, aa, dd, bb) - fcidump_->v(dd, aa, cc, bb);
        if (b == d) value += h(a, c);
        if (b == c) value -= h(a, d);
        if (a == d) value -= h(b, c);
        if (a == c) value += h(b, d);
        return value;
    }
    // Contraction of the cubic R term supplies the filled-core contribution.
    FL r_linear(uint16_t i, uint32_t a) const {
        const uint16_t aa = uint16_t(offset_ + a);
        FL value = FP(0.5) * fcidump_->t(i, aa);
        if (!is_right_) {
            for (uint32_t j = 0; j < space_.n_spinors; ++j)
                value += fcidump_->v(i, aa, j, j) - fcidump_->v(i, j, j, aa);
            value = xconj<FL>(value);
        }
        return value;
    }
    FL r_element(uint16_t i, uint32_t x, uint32_t a, uint32_t b) const {
        const uint16_t xx = uint16_t(offset_ + x);
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        FL value = fcidump_->v(i, aa, xx, bb) - fcidump_->v(i, bb, xx, aa);
        if (!is_right_)
            value = -xconj<FL>(value);
        if (x == b) value += r_linear(i, a);
        if (x == a) value -= r_linear(i, b);
        return value;
    }
    FL p_element(uint16_t i, uint16_t j, uint32_t a, uint32_t b) const {
        const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
        FL value = fcidump_->v(i, aa, j, bb) - fcidump_->v(i, bb, j, aa);
        return is_right_ ? value : -xconj<FL>(value);
    }

    template <typename Q, typename Emit>
    void one_body_row(int n, uint64_t row, const Q &q, FL shift,
                      const Emit &emit) const {
        if (n == 0)
            emit(row, shift);
        else if (n == 1) {
            for (uint32_t c = 0; c < space_.n_spinors; ++c)
                emit(c, q(uint32_t(row), c) + (row == c ? shift : FL(0)));
        } else if (n == 2) {
            const auto ab = space_.pair(row);
            const uint32_t a = ab[0], b = ab[1];
            emit(row, FL(q(a, a) + q(b, b)) + shift);
            for (uint32_t x = 0; x < space_.n_spinors; ++x) {
                if (x == a || x == b) continue;
                emit(SCIFockSpace::pair_index(std::min(x, b), std::max(x, b)),
                     x < b ? FL(q(a, x)) : -FL(q(a, x)));
                emit(SCIFockSpace::pair_index(std::min(a, x), std::max(a, x)),
                     a < x ? FL(q(b, x)) : -FL(q(b, x)));
            }
        }
    }

    template <typename Emit>
    void row_elements(const Operator &op, int bra_n, int ket_n, uint64_t row,
                      const Emit &emit) const {
        const uint16_t i = op.site_index.size() ? op.site_index[0] : 0;
        const uint16_t j = op.site_index.size() > 1 ? op.site_index[1] : 0;
        // On the filled reference, hole creation is electron annihilation.
        if (!is_right_) {
            bra_n = int(space_.n_spinors) - bra_n;
            ket_n = int(space_.n_spinors) - ket_n;
        }
        if (op.name == OpNames::I) {
            emit(row, FL(1));
        } else if (op.name == OpNames::H) {
            if (bra_n == 0)
                emit(row, full_energy_);
            else if (bra_n == 1)
                for (uint32_t c = 0; c < space_.n_spinors; ++c)
                    emit(c, h(uint32_t(row), c) +
                                (row == c ? full_energy_ : FL(0)));
            else if (bra_n == 2) {
                const auto ab = space_.pair(row);
                for (uint32_t d = 1; d < space_.n_spinors; ++d)
                    for (uint32_t c = 0; c < d; ++c)
                        emit(SCIFockSpace::pair_index(c, d),
                             h2(ab[0], ab[1], c, d) +
                                 (ab[0] == c && ab[1] == d ? full_energy_
                                                           : FL(0)));
            }
        } else if (op.name == (is_right_ ? OpNames::R : OpNames::RD)) {
            if (bra_n == 0)
                for (uint32_t a = 0; a < space_.n_spinors; ++a)
                    emit(a, r_linear(i, a));
            else
                for (uint32_t b = 1; b < space_.n_spinors; ++b)
                    for (uint32_t a = 0; a < b; ++a)
                        emit(SCIFockSpace::pair_index(a, b),
                             r_element(i, uint32_t(row), a, b));
        } else if (op.name == (is_right_ ? OpNames::RD : OpNames::R)) {
            if (bra_n == 1) {
                const FL linear =
                    is_right_ ? FP(0.5) * fcidump_->t(uint16_t(offset_ + row), i)
                              : xconj<FL>(r_linear(i, uint32_t(row)));
                emit(0, linear);
            } else {
                const auto ab = space_.pair(row);
                for (uint32_t x = 0; x < space_.n_spinors; ++x)
                    emit(x, xconj<FL>(r_element(i, x, ab[0], ab[1])));
            }
        } else if (op.name == (is_right_ ? OpNames::P : OpNames::PD)) {
            for (uint32_t b = 1; b < space_.n_spinors; ++b)
                for (uint32_t a = 0; a < b; ++a)
                    emit(SCIFockSpace::pair_index(a, b), p_element(i, j, a, b));
        } else if (op.name == (is_right_ ? OpNames::PD : OpNames::P)) {
            const auto ab = space_.pair(row);
            emit(0, xconj<FL>(p_element(i, j, ab[0], ab[1])));
        } else if (op.name == OpNames::Q) {
            const auto q = [&](uint32_t a, uint32_t b) {
                const uint16_t aa = uint16_t(offset_ + a), bb = uint16_t(offset_ + b);
                return fcidump_->v(i, j, aa, bb) - fcidump_->v(i, bb, aa, j);
            };
            FL shift = 0;
            if (!is_right_)
                for (uint32_t a = 0; a < space_.n_spinors; ++a)
                    shift += q(a, a);
            one_body_row(bra_n, row,
                         [&](uint32_t a, uint32_t b) {
                             return is_right_ ? q(a, b) : -q(b, a);
                         },
                         shift, emit);
        } else {
            uint32_t sites[4];
            bool creation[4];
            int length = 0;
            const uint32_t a = uint32_t(i - offset_), b = uint32_t(j - offset_);
            // Apply the adjoint word to the bra to obtain its unique ket.
            switch (op.name) {
            case OpNames::C: sites[0] = a; creation[0] = false; length = 1; break;
            case OpNames::D: sites[0] = a; creation[0] = true; length = 1; break;
            case OpNames::A:
                sites[0] = b; sites[1] = a;
                creation[0] = creation[1] = false; length = 2; break;
            case OpNames::AD:
                sites[0] = a; sites[1] = b;
                creation[0] = creation[1] = true; length = 2; break;
            case OpNames::B: case OpNames::N:
                sites[0] = op.name == OpNames::N ? a : b; sites[1] = a;
                creation[0] = true; creation[1] = false; length = 2; break;
            case OpNames::BD:
                sites[0] = b; sites[1] = a;
                creation[0] = false; creation[1] = true; length = 2; break;
            case OpNames::NN:
                sites[0] = b; sites[1] = b; sites[2] = a; sites[3] = a;
                creation[0] = creation[2] = true;
                creation[1] = creation[3] = false; length = 4; break;
            default: throw std::logic_error("Unvalidated spinor operator");
            }
            if (!is_right_)
                for (int k = 0; k < length; ++k)
                    creation[k] = !creation[k];
            int new_n = -1;
            uint64_t col = 0;
            const int sign = space_.apply_word(bra_n, row, sites, creation,
                                                length, new_n, col);
            if (sign && new_n == ket_n)
                emit(col, FL(sign));
        }
    }

    std::shared_ptr<SparseMatrix<S, FL>>
    build_operator(const Operator &op, uint64_t &bytes) const {
        auto mat = std::make_shared<CSRSparseMatrix<S, FL>>();
        mat->initialize(this->find_site_op_info(op.q_label));
        for (int b = 0; b < mat->info->n; ++b) {
            auto &block = *mat->csr_data[b];
            const uint64_t extent = uint64_t(block.m) * block.n;
            if (extent > uint64_t(std::numeric_limits<MKL_INT>::max()))
                throw std::overflow_error(
                    "SCIFockBigSite matrix extent exceeds MKL_INT capacity");
            if (uint64_t(block.m + 1) * sizeof(MKL_INT) >
                max_operator_bytes_ - operator_bytes_ - bytes)
                throw std::runtime_error("SCIFockBigSite operator budget exceeded");
            const S ket = mat->info->quanta[b].get_ket();
            const S bra = mat->info->quanta[b].get_bra(op.q_label);
            std::vector<MKL_INT> counts(block.m, 0);
            uint64_t nnz = 0;
            for (MKL_INT row = 0; row < block.m; ++row)
                row_elements(op, bra.n(), ket.n(), uint64_t(row),
                    [&](uint64_t col, FL value) {
                        if (!std::isfinite(std::abs(value)))
                            throw std::runtime_error(
                                "SCIFockBigSite nonfinite matrix element");
                        if (std::abs(value) > TINY) ++counts[row];
                    });
            for (auto count : counts) nnz += uint64_t(count);
            const uint64_t dense_bytes = extent * sizeof(FL);
            const uint64_t sparse_bytes = nnz * (sizeof(FL) + sizeof(MKL_INT)) +
                                          uint64_t(block.m + 1) * sizeof(MKL_INT);
            block.nnz = static_cast<MKL_INT>(dense_bytes <= sparse_bytes ? extent : nnz);
            const uint64_t needed = uint64_t(block.memory_size()) * sizeof(FL);
            if (needed > max_operator_bytes_ - operator_bytes_ - bytes)
                throw std::runtime_error("SCIFockBigSite operator budget exceeded");
            bytes += needed;
            block.allocate();
            if (block.nnz == extent)
                std::fill(block.data, block.data + extent, FL(0));
            else {
                block.rows[0] = 0;
                for (MKL_INT row = 0; row < block.m; ++row)
                    block.rows[row + 1] = block.rows[row] + counts[row];
            }
            std::vector<std::pair<MKL_INT, FL>> entries;
            for (MKL_INT row = 0; row < block.m; ++row) {
                entries.clear();
                row_elements(op, bra.n(), ket.n(), uint64_t(row),
                    [&](uint64_t col, FL value) {
                        if (std::abs(value) > TINY)
                            entries.emplace_back(static_cast<MKL_INT>(col), value);
                    });
                if (block.nnz == extent) {
                    for (const auto &entry : entries)
                        block.data[uint64_t(row) * block.n + entry.first] = entry.second;
                } else {
                    std::sort(entries.begin(), entries.end(),
                        [](const std::pair<MKL_INT, FL> &a,
                           const std::pair<MKL_INT, FL> &b) { return a.first < b.first; });
                    MKL_INT pos = block.rows[row];
                    for (const auto &entry : entries) {
                        block.cols[pos] = entry.first;
                        block.data[pos++] = entry.second;
                    }
                }
            }
        }
        return mat;
    }
};

} // namespace block2
