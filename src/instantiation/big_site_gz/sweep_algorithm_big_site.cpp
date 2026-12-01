/*
 * block2: Efficient MPO implementation of quantum chemistry DMRG
 * Copyright (C) 2026 block2 contributors
 * SPDX-License-Identifier: LGPL-3.0-or-later
 */

#include "../block2_big_site.hpp"

template struct block2::DMRGBigSite<block2::SGF, std::complex<double>, std::complex<double>>;
template struct block2::LinearBigSite<block2::SGF, std::complex<double>, std::complex<double>>;
