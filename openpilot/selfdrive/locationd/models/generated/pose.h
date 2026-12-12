#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_325550893783355094);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8957447558200098201);
void pose_H_mod_fun(double *state, double *out_4068003779822665626);
void pose_f_fun(double *state, double dt, double *out_3064041070379260471);
void pose_F_fun(double *state, double dt, double *out_4713466955896883052);
void pose_h_4(double *state, double *unused, double *out_5319678547410710692);
void pose_H_4(double *state, double *unused, double *out_3313842777767953019);
void pose_h_10(double *state, double *unused, double *out_4490998968706360584);
void pose_H_10(double *state, double *unused, double *out_7837264002874199929);
void pose_h_13(double *state, double *unused, double *out_1415195624153798768);
void pose_H_13(double *state, double *unused, double *out_101568952435620218);
void pose_h_14(double *state, double *unused, double *out_8867551271033145090);
void pose_H_14(double *state, double *unused, double *out_649398078571531510);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}