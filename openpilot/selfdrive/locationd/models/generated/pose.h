#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_1893036443978799118);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_7701607591979611413);
void pose_H_mod_fun(double *state, double *out_7959519637984641287);
void pose_f_fun(double *state, double dt, double *out_2936840769919160614);
void pose_F_fun(double *state, double dt, double *out_8769824835865985625);
void pose_h_4(double *state, double *unused, double *out_2890287364231407347);
void pose_H_4(double *state, double *unused, double *out_7213002356933961076);
void pose_h_10(double *state, double *unused, double *out_3769974600857698733);
void pose_H_10(double *state, double *unused, double *out_6605192533179427769);
void pose_h_13(double *state, double *unused, double *out_3260218233696027772);
void pose_H_13(double *state, double *unused, double *out_8021467891443257739);
void pose_h_14(double *state, double *unused, double *out_8209566563057297468);
void pose_H_14(double *state, double *unused, double *out_7270500860436106011);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}