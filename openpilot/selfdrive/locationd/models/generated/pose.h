#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_5021990848848308478);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_5839460376867559430);
void pose_H_mod_fun(double *state, double *out_8152012369541025366);
void pose_f_fun(double *state, double dt, double *out_8228077410939529521);
void pose_F_fun(double *state, double dt, double *out_1512246868147386489);
void pose_h_4(double *state, double *unused, double *out_5673540491165465637);
void pose_H_4(double *state, double *unused, double *out_1350370038110704908);
void pose_h_10(double *state, double *unused, double *out_2778792854689615805);
void pose_H_10(double *state, double *unused, double *out_6975695228676110858);
void pose_h_13(double *state, double *unused, double *out_6065858765044934323);
void pose_H_13(double *state, double *unused, double *out_4562643863443037709);
void pose_h_14(double *state, double *unused, double *out_8375431388355614667);
void pose_H_14(double *state, double *unused, double *out_5313610894450189437);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}