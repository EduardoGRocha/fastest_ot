// Target-specific definitions. Included by simd_kernels.cc for each target.
template <bool HAS_TREE_ARCS>
ReducedCostMinimum ScanRow(const double* local_costs, const double* targets,
                           double p_src, const int8_t* states_ptr, size_t rem) {
  const hn::ScalableTag<double> d;
  const hn::ScalableTag<int64_t> di;
  const size_t N = hn::Lanes(d);
  auto v_min = hn::Set(d, 0.0);
  auto v_best_arc = hn::Set(di, static_cast<int64_t>(-1));

  auto v_p_src = hn::Set(d, p_src);
  const auto v_iota = hn::Iota(di, 0);
  const auto v_4step = hn::Set(di, 4 * N);

  size_t i = 0;
  auto v_idx_A = v_iota;
  auto v_idx_B = hn::Add(v_idx_A, hn::Set(di, N));
  auto v_idx_C = hn::Add(v_idx_B, hn::Set(di, N));
  auto v_idx_D = hn::Add(v_idx_C, hn::Set(di, N));

  auto v_min_A = v_min;
  auto v_min_B = v_min;
  auto v_min_C = v_min;
  auto v_min_D = v_min;
  auto v_arc_A = v_best_arc;
  auto v_arc_B = v_best_arc;
  auto v_arc_C = v_best_arc;
  auto v_arc_D = v_best_arc;

  for (; i + 4 * N <= rem; i += 4 * N) {
    auto pt_A = hn::LoadU(d, &targets[i]);
    auto pt_B = hn::LoadU(d, &targets[i + N]);
    auto pt_C = hn::LoadU(d, &targets[i + 2 * N]);
    auto pt_D = hn::LoadU(d, &targets[i + 3 * N]);

    auto ct_A = hn::LoadU(d, &local_costs[i]);
    auto ct_B = hn::LoadU(d, &local_costs[i + N]);
    auto ct_C = hn::LoadU(d, &local_costs[i + 2 * N]);
    auto ct_D = hn::LoadU(d, &local_costs[i + 3 * N]);

    decltype(v_p_src) vc_A;
    decltype(v_p_src) vc_B;
    decltype(v_p_src) vc_C;
    decltype(v_p_src) vc_D;
    if constexpr (HAS_TREE_ARCS) {
      hn::Rebind<int8_t, decltype(di)> d8;
      const auto v_one_di = hn::Set(di, 1);
      auto d8_A = hn::LoadU(d8, &states_ptr[i]);
      auto d8_B = hn::LoadU(d8, &states_ptr[i + N]);
      auto d8_C = hn::LoadU(d8, &states_ptr[i + 2 * N]);
      auto d8_D = hn::LoadU(d8, &states_ptr[i + 3 * N]);

      auto vi_A = hn::PromoteTo(di, d8_A);
      auto vi_B = hn::PromoteTo(di, d8_B);
      auto vi_C = hn::PromoteTo(di, d8_C);
      auto vi_D = hn::PromoteTo(di, d8_D);

      vc_A = hn::IfThenElse(hn::RebindMask(d, hn::Eq(vi_A, v_one_di)),
                            hn::Sub(hn::Add(ct_A, v_p_src), pt_A), hn::Zero(d));
      vc_B = hn::IfThenElse(hn::RebindMask(d, hn::Eq(vi_B, v_one_di)),
                            hn::Sub(hn::Add(ct_B, v_p_src), pt_B), hn::Zero(d));
      vc_C = hn::IfThenElse(hn::RebindMask(d, hn::Eq(vi_C, v_one_di)),
                            hn::Sub(hn::Add(ct_C, v_p_src), pt_C), hn::Zero(d));
      vc_D = hn::IfThenElse(hn::RebindMask(d, hn::Eq(vi_D, v_one_di)),
                            hn::Sub(hn::Add(ct_D, v_p_src), pt_D), hn::Zero(d));
    } else {
      vc_A = hn::Sub(hn::Add(ct_A, v_p_src), pt_A);
      vc_B = hn::Sub(hn::Add(ct_B, v_p_src), pt_B);
      vc_C = hn::Sub(hn::Add(ct_C, v_p_src), pt_C);
      vc_D = hn::Sub(hn::Add(ct_D, v_p_src), pt_D);
    }

    auto m_A = hn::Lt(vc_A, v_min_A);
    auto m_B = hn::Lt(vc_B, v_min_B);
    auto m_C = hn::Lt(vc_C, v_min_C);
    auto m_D = hn::Lt(vc_D, v_min_D);

    v_min_A = hn::IfThenElse(m_A, vc_A, v_min_A);
    v_min_B = hn::IfThenElse(m_B, vc_B, v_min_B);
    v_min_C = hn::IfThenElse(m_C, vc_C, v_min_C);
    v_min_D = hn::IfThenElse(m_D, vc_D, v_min_D);

    v_arc_A = hn::IfThenElse(hn::RebindMask(di, m_A), v_idx_A, v_arc_A);
    v_arc_B = hn::IfThenElse(hn::RebindMask(di, m_B), v_idx_B, v_arc_B);
    v_arc_C = hn::IfThenElse(hn::RebindMask(di, m_C), v_idx_C, v_arc_C);
    v_arc_D = hn::IfThenElse(hn::RebindMask(di, m_D), v_idx_D, v_arc_D);

    v_idx_A = hn::Add(v_idx_A, v_4step);
    v_idx_B = hn::Add(v_idx_B, v_4step);
    v_idx_C = hn::Add(v_idx_C, v_4step);
    v_idx_D = hn::Add(v_idx_D, v_4step);
  }

  auto c_AB = hn::Lt(v_min_A, v_min_B);
  v_min = hn::IfThenElse(c_AB, v_min_A, v_min_B);
  v_best_arc = hn::IfThenElse(hn::RebindMask(di, c_AB), v_arc_A, v_arc_B);

  auto c_CD = hn::Lt(v_min_C, v_min_D);
  auto v_m_CD = hn::IfThenElse(c_CD, v_min_C, v_min_D);
  auto v_a_CD = hn::IfThenElse(hn::RebindMask(di, c_CD), v_arc_C, v_arc_D);

  auto c_final = hn::Lt(v_min, v_m_CD);
  v_min = hn::IfThenElse(c_final, v_min, v_m_CD);
  v_best_arc = hn::IfThenElse(hn::RebindMask(di, c_final), v_best_arc, v_a_CD);

  for (; i < rem; i += N) {
    size_t lanes = std::min(N, rem - i);
    auto mask_d = hn::FirstN(d, lanes);

    auto pt = hn::LoadN(d, targets + i, lanes);
    auto ct = hn::LoadN(d, local_costs + i, lanes);
    auto vc = hn::Sub(hn::Add(ct, v_p_src), pt);
    decltype(mask_d) m;
    if constexpr (HAS_TREE_ARCS) {
      hn::Rebind<int8_t, decltype(di)> d8;
      const auto v_one_di = hn::Set(di, 1);
      auto st = hn::PromoteTo(di, hn::LoadN(d8, states_ptr + i, lanes));
      auto state_mask = hn::RebindMask(d, hn::Eq(st, v_one_di));
      m = hn::And(hn::And(mask_d, state_mask), hn::Lt(vc, v_min));
    } else {
      m = hn::And(mask_d, hn::Lt(vc, v_min));
    }

    v_min = hn::IfThenElse(m, vc, v_min);
    auto v_idx = hn::Add(hn::Set(di, static_cast<int64_t>(i)), v_iota);
    v_best_arc = hn::IfThenElse(hn::RebindMask(di, m), v_idx, v_best_arc);
  }

  double temp_min[HWY_MAX_LANES_D(decltype(d))];
  int64_t temp_arc[HWY_MAX_LANES_D(decltype(di))];
  hn::StoreU(v_min, d, temp_min);
  hn::StoreU(v_best_arc, di, temp_arc);

  double final_min = 0;
  int64_t final_arc = -1;

  for (size_t k = 0; k < N; ++k) {
    if (temp_arc[k] != -1) {
      int64_t arc_val = temp_arc[k];
      if (temp_min[k] < final_min ||
          (temp_min[k] == final_min && arc_val < final_arc)) {
        final_min = temp_min[k];
        final_arc = arc_val;
      }
    }
  }

  return {final_min, final_arc};
}

ReducedCostMinimum ScanReducedCosts(const double* costs, const double* targets,
                                    double sourcePotential,
                                    const int8_t* eligible, size_t count) {
  return eligible
             ? ScanRow<true>(costs, targets, sourcePotential, eligible, count)
             : ScanRow<false>(costs, targets, sourcePotential, nullptr, count);
}
