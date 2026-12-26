#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void car_err_fun(double *nom_x, double *delta_x, double *out_6377507153030788492);
void car_inv_err_fun(double *nom_x, double *true_x, double *out_8246170981831709424);
void car_H_mod_fun(double *state, double *out_9136762004754008626);
void car_f_fun(double *state, double dt, double *out_6492863949005180137);
void car_F_fun(double *state, double dt, double *out_5288182417384106097);
void car_h_25(double *state, double *unused, double *out_5616422707825746703);
void car_H_25(double *state, double *unused, double *out_56426221158228611);
void car_h_24(double *state, double *unused, double *out_7274254639294747388);
void car_H_24(double *state, double *unused, double *out_2229075820163728177);
void car_h_30(double *state, double *unused, double *out_1154412518524604233);
void car_H_30(double *state, double *unused, double *out_2461906737349020016);
void car_h_26(double *state, double *unused, double *out_6156085786185449878);
void car_H_26(double *state, double *unused, double *out_3797929540032284835);
void car_h_27(double *state, double *unused, double *out_7828648098222959268);
void car_H_27(double *state, double *unused, double *out_4685500808532963233);
void car_h_29(double *state, double *unused, double *out_4191198569968936918);
void car_H_29(double *state, double *unused, double *out_2972138081663412200);
void car_h_28(double *state, double *unused, double *out_1036405124591227489);
void car_H_28(double *state, double *unused, double *out_2110260935406118374);
void car_h_31(double *state, double *unused, double *out_2668696717470261742);
void car_H_31(double *state, double *unused, double *out_25780259281268183);
void car_predict(double *in_x, double *in_P, double *in_Q, double dt);
void car_set_rotational_inertia(double x);
void car_set_center_to_front(double x);
void car_set_center_to_rear(double x);
void car_set_stiffness_front(double x);
void car_set_stiffness_rear(double x);
}