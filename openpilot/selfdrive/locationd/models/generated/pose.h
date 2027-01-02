#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_9216583109696954003);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_2167481693381500202);
void pose_H_mod_fun(double *state, double *out_4437735939813000897);
void pose_f_fun(double *state, double dt, double *out_3957796462437729436);
void pose_F_fun(double *state, double dt, double *out_6973067996849647153);
void pose_h_4(double *state, double *unused, double *out_1023334201191299959);
void pose_H_4(double *state, double *unused, double *out_5760209889551607363);
void pose_h_10(double *state, double *unused, double *out_2504184705434952103);
void pose_H_10(double *state, double *unused, double *out_3351750341368488463);
void pose_h_13(double *state, double *unused, double *out_7122033934026262260);
void pose_H_13(double *state, double *unused, double *out_2547936064219274562);
void pose_h_14(double *state, double *unused, double *out_3190443872996089872);
void pose_H_14(double *state, double *unused, double *out_1796969033212122834);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}