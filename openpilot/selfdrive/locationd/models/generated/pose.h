#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_2237119375460706393);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1180781287393608999);
void pose_H_mod_fun(double *state, double *out_1227232014655162702);
void pose_f_fun(double *state, double dt, double *out_5292339542472629360);
void pose_F_fun(double *state, double dt, double *out_8687253702951226026);
void pose_h_4(double *state, double *unused, double *out_6840893137739860640);
void pose_H_4(double *state, double *unused, double *out_4999039224499070274);
void pose_h_10(double *state, double *unused, double *out_7332206109034398728);
void pose_H_10(double *state, double *unused, double *out_7151450833202886347);
void pose_h_13(double *state, double *unused, double *out_2172823720052126642);
void pose_H_13(double *state, double *unused, double *out_8211313049831403075);
void pose_h_14(double *state, double *unused, double *out_3314977798998295347);
void pose_H_14(double *state, double *unused, double *out_8962280080838554803);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}