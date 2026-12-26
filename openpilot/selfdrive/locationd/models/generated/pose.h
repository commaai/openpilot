#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_6943669684353992040);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1323727608764158313);
void pose_H_mod_fun(double *state, double *out_1383647158266991692);
void pose_f_fun(double *state, double dt, double *out_1299352503944812947);
void pose_F_fun(double *state, double dt, double *out_2766693978712768830);
void pose_h_4(double *state, double *unused, double *out_1599680563156856021);
void pose_H_4(double *state, double *unused, double *out_7231728965018950413);
void pose_h_10(double *state, double *unused, double *out_7567311036571857577);
void pose_H_10(double *state, double *unused, double *out_5048638455396999194);
void pose_h_13(double *state, double *unused, double *out_178551655320590309);
void pose_H_13(double *state, double *unused, double *out_4019455139686617612);
void pose_h_14(double *state, double *unused, double *out_3751244397875504179);
void pose_H_14(double *state, double *unused, double *out_3268488108679465884);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}