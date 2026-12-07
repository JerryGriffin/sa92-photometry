"""把 pick_best10 的联合定标换成新色项模型（fit_color_transform + 误差传播）。"""
import pathlib

p = pathlib.Path("sa92_pick_best10.py")
t = p.read_text(encoding="utf-8")

t = t.replace(
    "from sa92_photometry import (",
    "from sa92_standards import coverage_report, fit_color_transform\nfrom sa92_photometry import (",
)

old_fit = '''    both_good = good_b & good_v
    if np.sum(both_good) >= 3:
        bv_cat = cat_b[std_ok][both_good] - cat_v[std_ok][both_good]
        bv_inst = s_phot_b["m_inst"].to_numpy()[both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        bv_ierr = np.sqrt(s_phot_b["m_inst_err"].to_numpy()[both_good] ** 2 + s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2)
        z_bv, c_bv, rms_bv, _ = robust_linear_fit(bv_inst, bv_cat, bv_ierr)

        v_diff = cat_v[std_ok][both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        v_err = np.sqrt(s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2 + cat_ev[std_ok][both_good] ** 2)
        z_v_col, c_v, rms_v, _ = robust_linear_fit(bv_cat, v_diff, v_err)
        use_color_term = True
        print(f"[定标] 零点 Z_B={zp_b:.4f}±{zp_eb:.4f}, Z_V={zp_v:.4f}±{zp_ev:.4f} | 色项 c_BV={c_bv:.4f}, c_V={c_v:.4f} (RMS_V={rms_v:.4f})")
    else:
        use_color_term = False
        print(f"[定标] 共同未饱和标准星不足 3 颗，采用单波段零点: Z_B={zp_b:.4f}±{zp_eb:.4f}, Z_V={zp_v:.4f}±{zp_ev:.4f}")'''

new_fit = '''    both_good = good_b & good_v
    model_bv = model_v = None
    if np.sum(both_good) >= 4:
        bv_cat = cat_b[std_ok][both_good] - cat_v[std_ok][both_good]
        bv_inst = s_phot_b["m_inst"].to_numpy()[both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        bv_ierr = np.sqrt(s_phot_b["m_inst_err"].to_numpy()[both_good] ** 2
                          + s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2)
        model_bv = fit_color_transform(bv_inst, bv_cat, bv_ierr, kind=args.color_model)
        print("[色项] " + model_bv.summary().replace("\\n", "\\n  "))

        v_diff = cat_v[std_ok][both_good] - s_phot_v["m_inst"].to_numpy()[both_good]
        v_err = np.sqrt(s_phot_v["m_inst_err"].to_numpy()[both_good] ** 2
                        + cat_ev[std_ok][both_good] ** 2)
        model_v = fit_color_transform(bv_cat, v_diff, v_err, kind="linear")
        print("[V定标] " + model_v.summary().replace("\\n", "\\n  "))
        use_color_term = True
    else:
        use_color_term = False
        print(f"[定标] 共同未饱和标准星不足 4 颗，采用单波段零点: "
              f"Z_B={zp_b:.4f}±{zp_eb:.4f}, Z_V={zp_v:.4f}±{zp_ev:.4f}")'''

assert old_fit in t, "fit block"
t = t.replace(old_fit, new_fit)

old_use = '''        if use_color_term:
            bv_val = z_bv + c_bv * (mb_inst - mv_inst)
            v_val = mv_inst + z_v_col + c_v * bv_val
            b_val = v_val + bv_val
            bv_err = float(np.sqrt((c_bv ** 2) * (eb_inst ** 2 + ev_inst ** 2) + rms_bv ** 2))
            v_err_tot = float(np.sqrt(ev_inst ** 2 + (c_v * bv_err) ** 2 + rms_v ** 2))
            b_err_tot = float(np.sqrt(v_err_tot ** 2 + bv_err ** 2))'''

new_use = '''        if use_color_term:
            bv_i = mb_inst - mv_inst
            bv_val = float(model_bv.predict(np.array([bv_i]))[0])
            bv_err = float(np.sqrt((float(model_bv.coef[1]) * np.hypot(eb_inst, ev_inst)) ** 2
                                   + model_bv.predict_sigma(np.array([bv_i]))[0] ** 2))
            v_val = mv_inst + float(model_v.predict(np.array([bv_val]))[0])
            v_err_tot = float(np.sqrt(ev_inst ** 2
                                      + model_v.predict_sigma(np.array([bv_val]))[0] ** 2))
            b_val = v_val + bv_val
            b_err_tot = float(np.sqrt(v_err_tot ** 2 + bv_err ** 2))'''

assert old_use in t, "use block"
t = t.replace(old_use, new_use)

# CLI: 色项模型选项
t = t.replace(
    '''    parser.add_argument("--aperture-factor", type=float, default=2.5)''',
    '''    parser.add_argument("--aperture-factor", type=float, default=2.5)
    parser.add_argument("--color-model", default="auto", choices=["auto", "linear", "quadratic"],
                        help="色项模型形式 (默认 auto)")''',
)
p.write_text(t, encoding="utf-8")
print("pick_best10 已改用新色项模型")
