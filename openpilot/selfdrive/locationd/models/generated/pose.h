#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_7072151741544717739);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_7679674135364489856);
void pose_H_mod_fun(double *state, double *out_1438157598278642218);
void pose_f_fun(double *state, double dt, double *out_2878354143045431254);
void pose_F_fun(double *state, double dt, double *out_9167467126176669203);
void pose_h_4(double *state, double *unused, double *out_2282502399296109745);
void pose_H_4(double *state, double *unused, double *out_8064224809373088056);
void pose_h_10(double *state, double *unused, double *out_5046909364658623789);
void pose_H_10(double *state, double *unused, double *out_2307354776019693225);
void pose_h_13(double *state, double *unused, double *out_937566907379513108);
void pose_H_13(double *state, double *unused, double *out_7170245439004130759);
void pose_h_14(double *state, double *unused, double *out_3060378974654146380);
void pose_H_14(double *state, double *unused, double *out_6419278407996979031);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}