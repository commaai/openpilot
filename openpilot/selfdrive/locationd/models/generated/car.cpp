#include "car.h"

namespace {
#define DIM 9
#define EDIM 9
#define MEDIM 9
typedef void (*Hfun)(double *, double *, double *);

double rotational_inertia;

void set_rotational_inertia(double x){ rotational_inertia = x;}

double center_to_front;

void set_center_to_front(double x){ center_to_front = x;}

double center_to_rear;

void set_center_to_rear(double x){ center_to_rear = x;}

double stiffness_front;

void set_stiffness_front(double x){ stiffness_front = x;}

double stiffness_rear;

void set_stiffness_rear(double x){ stiffness_rear = x;}
const static double MAHA_THRESH_25 = 3.8414588206941227;
const static double MAHA_THRESH_24 = 5.991464547107981;
const static double MAHA_THRESH_30 = 3.8414588206941227;
const static double MAHA_THRESH_26 = 3.8414588206941227;
const static double MAHA_THRESH_27 = 3.8414588206941227;
const static double MAHA_THRESH_29 = 3.8414588206941227;
const static double MAHA_THRESH_28 = 3.8414588206941227;
const static double MAHA_THRESH_31 = 3.8414588206941227;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_8971492660203290650) {
   out_8971492660203290650[0] = delta_x[0] + nom_x[0];
   out_8971492660203290650[1] = delta_x[1] + nom_x[1];
   out_8971492660203290650[2] = delta_x[2] + nom_x[2];
   out_8971492660203290650[3] = delta_x[3] + nom_x[3];
   out_8971492660203290650[4] = delta_x[4] + nom_x[4];
   out_8971492660203290650[5] = delta_x[5] + nom_x[5];
   out_8971492660203290650[6] = delta_x[6] + nom_x[6];
   out_8971492660203290650[7] = delta_x[7] + nom_x[7];
   out_8971492660203290650[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_7051130545439544805) {
   out_7051130545439544805[0] = -nom_x[0] + true_x[0];
   out_7051130545439544805[1] = -nom_x[1] + true_x[1];
   out_7051130545439544805[2] = -nom_x[2] + true_x[2];
   out_7051130545439544805[3] = -nom_x[3] + true_x[3];
   out_7051130545439544805[4] = -nom_x[4] + true_x[4];
   out_7051130545439544805[5] = -nom_x[5] + true_x[5];
   out_7051130545439544805[6] = -nom_x[6] + true_x[6];
   out_7051130545439544805[7] = -nom_x[7] + true_x[7];
   out_7051130545439544805[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_4598444335371124253) {
   out_4598444335371124253[0] = 1.0;
   out_4598444335371124253[1] = 0.0;
   out_4598444335371124253[2] = 0.0;
   out_4598444335371124253[3] = 0.0;
   out_4598444335371124253[4] = 0.0;
   out_4598444335371124253[5] = 0.0;
   out_4598444335371124253[6] = 0.0;
   out_4598444335371124253[7] = 0.0;
   out_4598444335371124253[8] = 0.0;
   out_4598444335371124253[9] = 0.0;
   out_4598444335371124253[10] = 1.0;
   out_4598444335371124253[11] = 0.0;
   out_4598444335371124253[12] = 0.0;
   out_4598444335371124253[13] = 0.0;
   out_4598444335371124253[14] = 0.0;
   out_4598444335371124253[15] = 0.0;
   out_4598444335371124253[16] = 0.0;
   out_4598444335371124253[17] = 0.0;
   out_4598444335371124253[18] = 0.0;
   out_4598444335371124253[19] = 0.0;
   out_4598444335371124253[20] = 1.0;
   out_4598444335371124253[21] = 0.0;
   out_4598444335371124253[22] = 0.0;
   out_4598444335371124253[23] = 0.0;
   out_4598444335371124253[24] = 0.0;
   out_4598444335371124253[25] = 0.0;
   out_4598444335371124253[26] = 0.0;
   out_4598444335371124253[27] = 0.0;
   out_4598444335371124253[28] = 0.0;
   out_4598444335371124253[29] = 0.0;
   out_4598444335371124253[30] = 1.0;
   out_4598444335371124253[31] = 0.0;
   out_4598444335371124253[32] = 0.0;
   out_4598444335371124253[33] = 0.0;
   out_4598444335371124253[34] = 0.0;
   out_4598444335371124253[35] = 0.0;
   out_4598444335371124253[36] = 0.0;
   out_4598444335371124253[37] = 0.0;
   out_4598444335371124253[38] = 0.0;
   out_4598444335371124253[39] = 0.0;
   out_4598444335371124253[40] = 1.0;
   out_4598444335371124253[41] = 0.0;
   out_4598444335371124253[42] = 0.0;
   out_4598444335371124253[43] = 0.0;
   out_4598444335371124253[44] = 0.0;
   out_4598444335371124253[45] = 0.0;
   out_4598444335371124253[46] = 0.0;
   out_4598444335371124253[47] = 0.0;
   out_4598444335371124253[48] = 0.0;
   out_4598444335371124253[49] = 0.0;
   out_4598444335371124253[50] = 1.0;
   out_4598444335371124253[51] = 0.0;
   out_4598444335371124253[52] = 0.0;
   out_4598444335371124253[53] = 0.0;
   out_4598444335371124253[54] = 0.0;
   out_4598444335371124253[55] = 0.0;
   out_4598444335371124253[56] = 0.0;
   out_4598444335371124253[57] = 0.0;
   out_4598444335371124253[58] = 0.0;
   out_4598444335371124253[59] = 0.0;
   out_4598444335371124253[60] = 1.0;
   out_4598444335371124253[61] = 0.0;
   out_4598444335371124253[62] = 0.0;
   out_4598444335371124253[63] = 0.0;
   out_4598444335371124253[64] = 0.0;
   out_4598444335371124253[65] = 0.0;
   out_4598444335371124253[66] = 0.0;
   out_4598444335371124253[67] = 0.0;
   out_4598444335371124253[68] = 0.0;
   out_4598444335371124253[69] = 0.0;
   out_4598444335371124253[70] = 1.0;
   out_4598444335371124253[71] = 0.0;
   out_4598444335371124253[72] = 0.0;
   out_4598444335371124253[73] = 0.0;
   out_4598444335371124253[74] = 0.0;
   out_4598444335371124253[75] = 0.0;
   out_4598444335371124253[76] = 0.0;
   out_4598444335371124253[77] = 0.0;
   out_4598444335371124253[78] = 0.0;
   out_4598444335371124253[79] = 0.0;
   out_4598444335371124253[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_2250419102093565240) {
   out_2250419102093565240[0] = state[0];
   out_2250419102093565240[1] = state[1];
   out_2250419102093565240[2] = state[2];
   out_2250419102093565240[3] = state[3];
   out_2250419102093565240[4] = state[4];
   out_2250419102093565240[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_2250419102093565240[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_2250419102093565240[7] = state[7];
   out_2250419102093565240[8] = state[8];
}
void F_fun(double *state, double dt, double *out_1187000361679633057) {
   out_1187000361679633057[0] = 1;
   out_1187000361679633057[1] = 0;
   out_1187000361679633057[2] = 0;
   out_1187000361679633057[3] = 0;
   out_1187000361679633057[4] = 0;
   out_1187000361679633057[5] = 0;
   out_1187000361679633057[6] = 0;
   out_1187000361679633057[7] = 0;
   out_1187000361679633057[8] = 0;
   out_1187000361679633057[9] = 0;
   out_1187000361679633057[10] = 1;
   out_1187000361679633057[11] = 0;
   out_1187000361679633057[12] = 0;
   out_1187000361679633057[13] = 0;
   out_1187000361679633057[14] = 0;
   out_1187000361679633057[15] = 0;
   out_1187000361679633057[16] = 0;
   out_1187000361679633057[17] = 0;
   out_1187000361679633057[18] = 0;
   out_1187000361679633057[19] = 0;
   out_1187000361679633057[20] = 1;
   out_1187000361679633057[21] = 0;
   out_1187000361679633057[22] = 0;
   out_1187000361679633057[23] = 0;
   out_1187000361679633057[24] = 0;
   out_1187000361679633057[25] = 0;
   out_1187000361679633057[26] = 0;
   out_1187000361679633057[27] = 0;
   out_1187000361679633057[28] = 0;
   out_1187000361679633057[29] = 0;
   out_1187000361679633057[30] = 1;
   out_1187000361679633057[31] = 0;
   out_1187000361679633057[32] = 0;
   out_1187000361679633057[33] = 0;
   out_1187000361679633057[34] = 0;
   out_1187000361679633057[35] = 0;
   out_1187000361679633057[36] = 0;
   out_1187000361679633057[37] = 0;
   out_1187000361679633057[38] = 0;
   out_1187000361679633057[39] = 0;
   out_1187000361679633057[40] = 1;
   out_1187000361679633057[41] = 0;
   out_1187000361679633057[42] = 0;
   out_1187000361679633057[43] = 0;
   out_1187000361679633057[44] = 0;
   out_1187000361679633057[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_1187000361679633057[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_1187000361679633057[47] = -dt*stiffness_front*state[0]/state[1];
   out_1187000361679633057[48] = -dt*stiffness_front*state[0]/state[1];
   out_1187000361679633057[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_1187000361679633057[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_1187000361679633057[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_1187000361679633057[52] = dt*stiffness_front*state[0]/state[1];
   out_1187000361679633057[53] = -9.8100000000000005*dt;
   out_1187000361679633057[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_1187000361679633057[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_1187000361679633057[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_1187000361679633057[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_1187000361679633057[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_1187000361679633057[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_1187000361679633057[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_1187000361679633057[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_1187000361679633057[62] = 0;
   out_1187000361679633057[63] = 0;
   out_1187000361679633057[64] = 0;
   out_1187000361679633057[65] = 0;
   out_1187000361679633057[66] = 0;
   out_1187000361679633057[67] = 0;
   out_1187000361679633057[68] = 0;
   out_1187000361679633057[69] = 0;
   out_1187000361679633057[70] = 1;
   out_1187000361679633057[71] = 0;
   out_1187000361679633057[72] = 0;
   out_1187000361679633057[73] = 0;
   out_1187000361679633057[74] = 0;
   out_1187000361679633057[75] = 0;
   out_1187000361679633057[76] = 0;
   out_1187000361679633057[77] = 0;
   out_1187000361679633057[78] = 0;
   out_1187000361679633057[79] = 0;
   out_1187000361679633057[80] = 1;
}
void h_25(double *state, double *unused, double *out_782952625296280019) {
   out_782952625296280019[0] = state[6];
}
void H_25(double *state, double *unused, double *out_305247489813540587) {
   out_305247489813540587[0] = 0;
   out_305247489813540587[1] = 0;
   out_305247489813540587[2] = 0;
   out_305247489813540587[3] = 0;
   out_305247489813540587[4] = 0;
   out_305247489813540587[5] = 0;
   out_305247489813540587[6] = 1;
   out_305247489813540587[7] = 0;
   out_305247489813540587[8] = 0;
}
void h_24(double *state, double *unused, double *out_1004359505732244610) {
   out_1004359505732244610[0] = state[4];
   out_1004359505732244610[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2482461913420690560) {
   out_2482461913420690560[0] = 0;
   out_2482461913420690560[1] = 0;
   out_2482461913420690560[2] = 0;
   out_2482461913420690560[3] = 0;
   out_2482461913420690560[4] = 1;
   out_2482461913420690560[5] = 0;
   out_2482461913420690560[6] = 0;
   out_2482461913420690560[7] = 0;
   out_2482461913420690560[8] = 0;
   out_2482461913420690560[9] = 0;
   out_2482461913420690560[10] = 0;
   out_2482461913420690560[11] = 0;
   out_2482461913420690560[12] = 0;
   out_2482461913420690560[13] = 0;
   out_2482461913420690560[14] = 1;
   out_2482461913420690560[15] = 0;
   out_2482461913420690560[16] = 0;
   out_2482461913420690560[17] = 0;
}
void h_30(double *state, double *unused, double *out_5035790184059993176) {
   out_5035790184059993176[0] = state[4];
}
void H_30(double *state, double *unused, double *out_2823580448320789214) {
   out_2823580448320789214[0] = 0;
   out_2823580448320789214[1] = 0;
   out_2823580448320789214[2] = 0;
   out_2823580448320789214[3] = 0;
   out_2823580448320789214[4] = 1;
   out_2823580448320789214[5] = 0;
   out_2823580448320789214[6] = 0;
   out_2823580448320789214[7] = 0;
   out_2823580448320789214[8] = 0;
}
void h_26(double *state, double *unused, double *out_4092280331158330741) {
   out_4092280331158330741[0] = state[7];
}
void H_26(double *state, double *unused, double *out_3609773459574341188) {
   out_3609773459574341188[0] = 0;
   out_3609773459574341188[1] = 0;
   out_3609773459574341188[2] = 0;
   out_3609773459574341188[3] = 0;
   out_3609773459574341188[4] = 0;
   out_3609773459574341188[5] = 0;
   out_3609773459574341188[6] = 0;
   out_3609773459574341188[7] = 1;
   out_3609773459574341188[8] = 0;
}
void h_27(double *state, double *unused, double *out_179636740619802502) {
   out_179636740619802502[0] = state[3];
}
void H_27(double *state, double *unused, double *out_5047174519504732431) {
   out_5047174519504732431[0] = 0;
   out_5047174519504732431[1] = 0;
   out_5047174519504732431[2] = 0;
   out_5047174519504732431[3] = 1;
   out_5047174519504732431[4] = 0;
   out_5047174519504732431[5] = 0;
   out_5047174519504732431[6] = 0;
   out_5047174519504732431[7] = 0;
   out_5047174519504732431[8] = 0;
}
void h_29(double *state, double *unused, double *out_2768089249735682459) {
   out_2768089249735682459[0] = state[1];
}
void H_29(double *state, double *unused, double *out_3333811792635181398) {
   out_3333811792635181398[0] = 0;
   out_3333811792635181398[1] = 1;
   out_3333811792635181398[2] = 0;
   out_3333811792635181398[3] = 0;
   out_3333811792635181398[4] = 0;
   out_3333811792635181398[5] = 0;
   out_3333811792635181398[6] = 0;
   out_3333811792635181398[7] = 0;
   out_3333811792635181398[8] = 0;
}
void h_28(double *state, double *unused, double *out_4822036527041043143) {
   out_4822036527041043143[0] = state[0];
}
void H_28(double *state, double *unused, double *out_1748587224434349176) {
   out_1748587224434349176[0] = 1;
   out_1748587224434349176[1] = 0;
   out_1748587224434349176[2] = 0;
   out_1748587224434349176[3] = 0;
   out_1748587224434349176[4] = 0;
   out_1748587224434349176[5] = 0;
   out_1748587224434349176[6] = 0;
   out_1748587224434349176[7] = 0;
   out_1748587224434349176[8] = 0;
}
void h_31(double *state, double *unused, double *out_4420402153550302369) {
   out_4420402153550302369[0] = state[8];
}
void H_31(double *state, double *unused, double *out_2983565357340989712) {
   out_2983565357340989712[0] = 0;
   out_2983565357340989712[1] = 0;
   out_2983565357340989712[2] = 0;
   out_2983565357340989712[3] = 0;
   out_2983565357340989712[4] = 0;
   out_2983565357340989712[5] = 0;
   out_2983565357340989712[6] = 0;
   out_2983565357340989712[7] = 0;
   out_2983565357340989712[8] = 1;
}
#include <eigen3/Eigen/Dense>
#include <iostream>

typedef Eigen::Matrix<double, DIM, DIM, Eigen::RowMajor> DDM;
typedef Eigen::Matrix<double, EDIM, EDIM, Eigen::RowMajor> EEM;
typedef Eigen::Matrix<double, DIM, EDIM, Eigen::RowMajor> DEM;

void predict(double *in_x, double *in_P, double *in_Q, double dt) {
  typedef Eigen::Matrix<double, MEDIM, MEDIM, Eigen::RowMajor> RRM;

  double nx[DIM] = {0};
  double in_F[EDIM*EDIM] = {0};

  // functions from sympy
  f_fun(in_x, dt, nx);
  F_fun(in_x, dt, in_F);


  EEM F(in_F);
  EEM P(in_P);
  EEM Q(in_Q);

  RRM F_main = F.topLeftCorner(MEDIM, MEDIM);
  P.topLeftCorner(MEDIM, MEDIM) = (F_main * P.topLeftCorner(MEDIM, MEDIM)) * F_main.transpose();
  P.topRightCorner(MEDIM, EDIM - MEDIM) = F_main * P.topRightCorner(MEDIM, EDIM - MEDIM);
  P.bottomLeftCorner(EDIM - MEDIM, MEDIM) = P.bottomLeftCorner(EDIM - MEDIM, MEDIM) * F_main.transpose();

  P = P + dt*Q;

  // copy out state
  memcpy(in_x, nx, DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
}

// note: extra_args dim only correct when null space projecting
// otherwise 1
template <int ZDIM, int EADIM, bool MAHA_TEST>
void update(double *in_x, double *in_P, Hfun h_fun, Hfun H_fun, Hfun Hea_fun, double *in_z, double *in_R, double *in_ea, double MAHA_THRESHOLD) {
  typedef Eigen::Matrix<double, ZDIM, ZDIM, Eigen::RowMajor> ZZM;
  typedef Eigen::Matrix<double, ZDIM, DIM, Eigen::RowMajor> ZDM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, EDIM, Eigen::RowMajor> XEM;
  //typedef Eigen::Matrix<double, EDIM, ZDIM, Eigen::RowMajor> EZM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, 1> X1M;
  typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> XXM;

  double in_hx[ZDIM] = {0};
  double in_H[ZDIM * DIM] = {0};
  double in_H_mod[EDIM * DIM] = {0};
  double delta_x[EDIM] = {0};
  double x_new[DIM] = {0};


  // state x, P
  Eigen::Matrix<double, ZDIM, 1> z(in_z);
  EEM P(in_P);
  ZZM pre_R(in_R);

  // functions from sympy
  h_fun(in_x, in_ea, in_hx);
  H_fun(in_x, in_ea, in_H);
  ZDM pre_H(in_H);

  // get y (y = z - hx)
  Eigen::Matrix<double, ZDIM, 1> pre_y(in_hx); pre_y = z - pre_y;
  X1M y; XXM H; XXM R;
  if (Hea_fun){
    typedef Eigen::Matrix<double, ZDIM, EADIM, Eigen::RowMajor> ZAM;
    double in_Hea[ZDIM * EADIM] = {0};
    Hea_fun(in_x, in_ea, in_Hea);
    ZAM Hea(in_Hea);
    XXM A = Hea.transpose().fullPivLu().kernel();


    y = A.transpose() * pre_y;
    H = A.transpose() * pre_H;
    R = A.transpose() * pre_R * A;
  } else {
    y = pre_y;
    H = pre_H;
    R = pre_R;
  }
  // get modified H
  H_mod_fun(in_x, in_H_mod);
  DEM H_mod(in_H_mod);
  XEM H_err = H * H_mod;

  // Do mahalobis distance test
  if (MAHA_TEST){
    XXM a = (H_err * P * H_err.transpose() + R).inverse();
    double maha_dist = y.transpose() * a * y;
    if (maha_dist > MAHA_THRESHOLD){
      R = 1.0e16 * R;
    }
  }

  // Outlier resilient weighting
  double weight = 1;//(1.5)/(1 + y.squaredNorm()/R.sum());

  // kalman gains and I_KH
  XXM S = ((H_err * P) * H_err.transpose()) + R/weight;
  XEM KT = S.fullPivLu().solve(H_err * P.transpose());
  //EZM K = KT.transpose(); TODO: WHY DOES THIS NOT COMPILE?
  //EZM K = S.fullPivLu().solve(H_err * P.transpose()).transpose();
  //std::cout << "Here is the matrix rot:\n" << K << std::endl;
  EEM I_KH = Eigen::Matrix<double, EDIM, EDIM>::Identity() - (KT.transpose() * H_err);

  // update state by injecting dx
  Eigen::Matrix<double, EDIM, 1> dx(delta_x);
  dx  = (KT.transpose() * y);
  memcpy(delta_x, dx.data(), EDIM * sizeof(double));
  err_fun(in_x, delta_x, x_new);
  Eigen::Matrix<double, DIM, 1> x(x_new);

  // update cov
  P = ((I_KH * P) * I_KH.transpose()) + ((KT.transpose() * R) * KT);

  // copy out state
  memcpy(in_x, x.data(), DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
  memcpy(in_z, y.data(), y.rows() * sizeof(double));
}




}
extern "C" {

void car_update_25(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_25, H_25, NULL, in_z, in_R, in_ea, MAHA_THRESH_25);
}
void car_update_24(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<2, 3, 0>(in_x, in_P, h_24, H_24, NULL, in_z, in_R, in_ea, MAHA_THRESH_24);
}
void car_update_30(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_30, H_30, NULL, in_z, in_R, in_ea, MAHA_THRESH_30);
}
void car_update_26(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_26, H_26, NULL, in_z, in_R, in_ea, MAHA_THRESH_26);
}
void car_update_27(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_27, H_27, NULL, in_z, in_R, in_ea, MAHA_THRESH_27);
}
void car_update_29(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_29, H_29, NULL, in_z, in_R, in_ea, MAHA_THRESH_29);
}
void car_update_28(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_28, H_28, NULL, in_z, in_R, in_ea, MAHA_THRESH_28);
}
void car_update_31(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<1, 3, 0>(in_x, in_P, h_31, H_31, NULL, in_z, in_R, in_ea, MAHA_THRESH_31);
}
void car_err_fun(double *nom_x, double *delta_x, double *out_8971492660203290650) {
  err_fun(nom_x, delta_x, out_8971492660203290650);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_7051130545439544805) {
  inv_err_fun(nom_x, true_x, out_7051130545439544805);
}
void car_H_mod_fun(double *state, double *out_4598444335371124253) {
  H_mod_fun(state, out_4598444335371124253);
}
void car_f_fun(double *state, double dt, double *out_2250419102093565240) {
  f_fun(state,  dt, out_2250419102093565240);
}
void car_F_fun(double *state, double dt, double *out_1187000361679633057) {
  F_fun(state,  dt, out_1187000361679633057);
}
void car_h_25(double *state, double *unused, double *out_782952625296280019) {
  h_25(state, unused, out_782952625296280019);
}
void car_H_25(double *state, double *unused, double *out_305247489813540587) {
  H_25(state, unused, out_305247489813540587);
}
void car_h_24(double *state, double *unused, double *out_1004359505732244610) {
  h_24(state, unused, out_1004359505732244610);
}
void car_H_24(double *state, double *unused, double *out_2482461913420690560) {
  H_24(state, unused, out_2482461913420690560);
}
void car_h_30(double *state, double *unused, double *out_5035790184059993176) {
  h_30(state, unused, out_5035790184059993176);
}
void car_H_30(double *state, double *unused, double *out_2823580448320789214) {
  H_30(state, unused, out_2823580448320789214);
}
void car_h_26(double *state, double *unused, double *out_4092280331158330741) {
  h_26(state, unused, out_4092280331158330741);
}
void car_H_26(double *state, double *unused, double *out_3609773459574341188) {
  H_26(state, unused, out_3609773459574341188);
}
void car_h_27(double *state, double *unused, double *out_179636740619802502) {
  h_27(state, unused, out_179636740619802502);
}
void car_H_27(double *state, double *unused, double *out_5047174519504732431) {
  H_27(state, unused, out_5047174519504732431);
}
void car_h_29(double *state, double *unused, double *out_2768089249735682459) {
  h_29(state, unused, out_2768089249735682459);
}
void car_H_29(double *state, double *unused, double *out_3333811792635181398) {
  H_29(state, unused, out_3333811792635181398);
}
void car_h_28(double *state, double *unused, double *out_4822036527041043143) {
  h_28(state, unused, out_4822036527041043143);
}
void car_H_28(double *state, double *unused, double *out_1748587224434349176) {
  H_28(state, unused, out_1748587224434349176);
}
void car_h_31(double *state, double *unused, double *out_4420402153550302369) {
  h_31(state, unused, out_4420402153550302369);
}
void car_H_31(double *state, double *unused, double *out_2983565357340989712) {
  H_31(state, unused, out_2983565357340989712);
}
void car_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
void car_set_rotational_inertia(double x) {
  set_rotational_inertia(x);
}
void car_set_center_to_front(double x) {
  set_center_to_front(x);
}
void car_set_center_to_rear(double x) {
  set_center_to_rear(x);
}
void car_set_stiffness_front(double x) {
  set_stiffness_front(x);
}
void car_set_stiffness_rear(double x) {
  set_stiffness_rear(x);
}
}

const EKF car = {
  .name = "car",
  .kinds = { 25, 24, 30, 26, 27, 29, 28, 31 },
  .feature_kinds = {  },
  .f_fun = car_f_fun,
  .F_fun = car_F_fun,
  .err_fun = car_err_fun,
  .inv_err_fun = car_inv_err_fun,
  .H_mod_fun = car_H_mod_fun,
  .predict = car_predict,
  .hs = {
    { 25, car_h_25 },
    { 24, car_h_24 },
    { 30, car_h_30 },
    { 26, car_h_26 },
    { 27, car_h_27 },
    { 29, car_h_29 },
    { 28, car_h_28 },
    { 31, car_h_31 },
  },
  .Hs = {
    { 25, car_H_25 },
    { 24, car_H_24 },
    { 30, car_H_30 },
    { 26, car_H_26 },
    { 27, car_H_27 },
    { 29, car_H_29 },
    { 28, car_H_28 },
    { 31, car_H_31 },
  },
  .updates = {
    { 25, car_update_25 },
    { 24, car_update_24 },
    { 30, car_update_30 },
    { 26, car_update_26 },
    { 27, car_update_27 },
    { 29, car_update_29 },
    { 28, car_update_28 },
    { 31, car_update_31 },
  },
  .Hes = {
  },
  .sets = {
    { "rotational_inertia", car_set_rotational_inertia },
    { "center_to_front", car_set_center_to_front },
    { "center_to_rear", car_set_center_to_rear },
    { "stiffness_front", car_set_stiffness_front },
    { "stiffness_rear", car_set_stiffness_rear },
  },
  .extra_routines = {
  },
};

ekf_lib_init(car)
