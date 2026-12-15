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
void err_fun(double *nom_x, double *delta_x, double *out_7978618377738308997) {
   out_7978618377738308997[0] = delta_x[0] + nom_x[0];
   out_7978618377738308997[1] = delta_x[1] + nom_x[1];
   out_7978618377738308997[2] = delta_x[2] + nom_x[2];
   out_7978618377738308997[3] = delta_x[3] + nom_x[3];
   out_7978618377738308997[4] = delta_x[4] + nom_x[4];
   out_7978618377738308997[5] = delta_x[5] + nom_x[5];
   out_7978618377738308997[6] = delta_x[6] + nom_x[6];
   out_7978618377738308997[7] = delta_x[7] + nom_x[7];
   out_7978618377738308997[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_362826506034361095) {
   out_362826506034361095[0] = -nom_x[0] + true_x[0];
   out_362826506034361095[1] = -nom_x[1] + true_x[1];
   out_362826506034361095[2] = -nom_x[2] + true_x[2];
   out_362826506034361095[3] = -nom_x[3] + true_x[3];
   out_362826506034361095[4] = -nom_x[4] + true_x[4];
   out_362826506034361095[5] = -nom_x[5] + true_x[5];
   out_362826506034361095[6] = -nom_x[6] + true_x[6];
   out_362826506034361095[7] = -nom_x[7] + true_x[7];
   out_362826506034361095[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_4178911389518317557) {
   out_4178911389518317557[0] = 1.0;
   out_4178911389518317557[1] = 0.0;
   out_4178911389518317557[2] = 0.0;
   out_4178911389518317557[3] = 0.0;
   out_4178911389518317557[4] = 0.0;
   out_4178911389518317557[5] = 0.0;
   out_4178911389518317557[6] = 0.0;
   out_4178911389518317557[7] = 0.0;
   out_4178911389518317557[8] = 0.0;
   out_4178911389518317557[9] = 0.0;
   out_4178911389518317557[10] = 1.0;
   out_4178911389518317557[11] = 0.0;
   out_4178911389518317557[12] = 0.0;
   out_4178911389518317557[13] = 0.0;
   out_4178911389518317557[14] = 0.0;
   out_4178911389518317557[15] = 0.0;
   out_4178911389518317557[16] = 0.0;
   out_4178911389518317557[17] = 0.0;
   out_4178911389518317557[18] = 0.0;
   out_4178911389518317557[19] = 0.0;
   out_4178911389518317557[20] = 1.0;
   out_4178911389518317557[21] = 0.0;
   out_4178911389518317557[22] = 0.0;
   out_4178911389518317557[23] = 0.0;
   out_4178911389518317557[24] = 0.0;
   out_4178911389518317557[25] = 0.0;
   out_4178911389518317557[26] = 0.0;
   out_4178911389518317557[27] = 0.0;
   out_4178911389518317557[28] = 0.0;
   out_4178911389518317557[29] = 0.0;
   out_4178911389518317557[30] = 1.0;
   out_4178911389518317557[31] = 0.0;
   out_4178911389518317557[32] = 0.0;
   out_4178911389518317557[33] = 0.0;
   out_4178911389518317557[34] = 0.0;
   out_4178911389518317557[35] = 0.0;
   out_4178911389518317557[36] = 0.0;
   out_4178911389518317557[37] = 0.0;
   out_4178911389518317557[38] = 0.0;
   out_4178911389518317557[39] = 0.0;
   out_4178911389518317557[40] = 1.0;
   out_4178911389518317557[41] = 0.0;
   out_4178911389518317557[42] = 0.0;
   out_4178911389518317557[43] = 0.0;
   out_4178911389518317557[44] = 0.0;
   out_4178911389518317557[45] = 0.0;
   out_4178911389518317557[46] = 0.0;
   out_4178911389518317557[47] = 0.0;
   out_4178911389518317557[48] = 0.0;
   out_4178911389518317557[49] = 0.0;
   out_4178911389518317557[50] = 1.0;
   out_4178911389518317557[51] = 0.0;
   out_4178911389518317557[52] = 0.0;
   out_4178911389518317557[53] = 0.0;
   out_4178911389518317557[54] = 0.0;
   out_4178911389518317557[55] = 0.0;
   out_4178911389518317557[56] = 0.0;
   out_4178911389518317557[57] = 0.0;
   out_4178911389518317557[58] = 0.0;
   out_4178911389518317557[59] = 0.0;
   out_4178911389518317557[60] = 1.0;
   out_4178911389518317557[61] = 0.0;
   out_4178911389518317557[62] = 0.0;
   out_4178911389518317557[63] = 0.0;
   out_4178911389518317557[64] = 0.0;
   out_4178911389518317557[65] = 0.0;
   out_4178911389518317557[66] = 0.0;
   out_4178911389518317557[67] = 0.0;
   out_4178911389518317557[68] = 0.0;
   out_4178911389518317557[69] = 0.0;
   out_4178911389518317557[70] = 1.0;
   out_4178911389518317557[71] = 0.0;
   out_4178911389518317557[72] = 0.0;
   out_4178911389518317557[73] = 0.0;
   out_4178911389518317557[74] = 0.0;
   out_4178911389518317557[75] = 0.0;
   out_4178911389518317557[76] = 0.0;
   out_4178911389518317557[77] = 0.0;
   out_4178911389518317557[78] = 0.0;
   out_4178911389518317557[79] = 0.0;
   out_4178911389518317557[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_6134425896418383353) {
   out_6134425896418383353[0] = state[0];
   out_6134425896418383353[1] = state[1];
   out_6134425896418383353[2] = state[2];
   out_6134425896418383353[3] = state[3];
   out_6134425896418383353[4] = state[4];
   out_6134425896418383353[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_6134425896418383353[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_6134425896418383353[7] = state[7];
   out_6134425896418383353[8] = state[8];
}
void F_fun(double *state, double dt, double *out_5332552276176153941) {
   out_5332552276176153941[0] = 1;
   out_5332552276176153941[1] = 0;
   out_5332552276176153941[2] = 0;
   out_5332552276176153941[3] = 0;
   out_5332552276176153941[4] = 0;
   out_5332552276176153941[5] = 0;
   out_5332552276176153941[6] = 0;
   out_5332552276176153941[7] = 0;
   out_5332552276176153941[8] = 0;
   out_5332552276176153941[9] = 0;
   out_5332552276176153941[10] = 1;
   out_5332552276176153941[11] = 0;
   out_5332552276176153941[12] = 0;
   out_5332552276176153941[13] = 0;
   out_5332552276176153941[14] = 0;
   out_5332552276176153941[15] = 0;
   out_5332552276176153941[16] = 0;
   out_5332552276176153941[17] = 0;
   out_5332552276176153941[18] = 0;
   out_5332552276176153941[19] = 0;
   out_5332552276176153941[20] = 1;
   out_5332552276176153941[21] = 0;
   out_5332552276176153941[22] = 0;
   out_5332552276176153941[23] = 0;
   out_5332552276176153941[24] = 0;
   out_5332552276176153941[25] = 0;
   out_5332552276176153941[26] = 0;
   out_5332552276176153941[27] = 0;
   out_5332552276176153941[28] = 0;
   out_5332552276176153941[29] = 0;
   out_5332552276176153941[30] = 1;
   out_5332552276176153941[31] = 0;
   out_5332552276176153941[32] = 0;
   out_5332552276176153941[33] = 0;
   out_5332552276176153941[34] = 0;
   out_5332552276176153941[35] = 0;
   out_5332552276176153941[36] = 0;
   out_5332552276176153941[37] = 0;
   out_5332552276176153941[38] = 0;
   out_5332552276176153941[39] = 0;
   out_5332552276176153941[40] = 1;
   out_5332552276176153941[41] = 0;
   out_5332552276176153941[42] = 0;
   out_5332552276176153941[43] = 0;
   out_5332552276176153941[44] = 0;
   out_5332552276176153941[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_5332552276176153941[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_5332552276176153941[47] = -dt*stiffness_front*state[0]/state[1];
   out_5332552276176153941[48] = -dt*stiffness_front*state[0]/state[1];
   out_5332552276176153941[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_5332552276176153941[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_5332552276176153941[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_5332552276176153941[52] = dt*stiffness_front*state[0]/state[1];
   out_5332552276176153941[53] = -9.8100000000000005*dt;
   out_5332552276176153941[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_5332552276176153941[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_5332552276176153941[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5332552276176153941[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5332552276176153941[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_5332552276176153941[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_5332552276176153941[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_5332552276176153941[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5332552276176153941[62] = 0;
   out_5332552276176153941[63] = 0;
   out_5332552276176153941[64] = 0;
   out_5332552276176153941[65] = 0;
   out_5332552276176153941[66] = 0;
   out_5332552276176153941[67] = 0;
   out_5332552276176153941[68] = 0;
   out_5332552276176153941[69] = 0;
   out_5332552276176153941[70] = 1;
   out_5332552276176153941[71] = 0;
   out_5332552276176153941[72] = 0;
   out_5332552276176153941[73] = 0;
   out_5332552276176153941[74] = 0;
   out_5332552276176153941[75] = 0;
   out_5332552276176153941[76] = 0;
   out_5332552276176153941[77] = 0;
   out_5332552276176153941[78] = 0;
   out_5332552276176153941[79] = 0;
   out_5332552276176153941[80] = 1;
}
void h_25(double *state, double *unused, double *out_2537298113400958063) {
   out_2537298113400958063[0] = state[6];
}
void H_25(double *state, double *unused, double *out_655862750872952409) {
   out_655862750872952409[0] = 0;
   out_655862750872952409[1] = 0;
   out_655862750872952409[2] = 0;
   out_655862750872952409[3] = 0;
   out_655862750872952409[4] = 0;
   out_655862750872952409[5] = 0;
   out_655862750872952409[6] = 1;
   out_655862750872952409[7] = 0;
   out_655862750872952409[8] = 0;
}
void h_24(double *state, double *unused, double *out_8939941029962228488) {
   out_8939941029962228488[0] = state[4];
   out_8939941029962228488[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2833077174480102382) {
   out_2833077174480102382[0] = 0;
   out_2833077174480102382[1] = 0;
   out_2833077174480102382[2] = 0;
   out_2833077174480102382[3] = 0;
   out_2833077174480102382[4] = 1;
   out_2833077174480102382[5] = 0;
   out_2833077174480102382[6] = 0;
   out_2833077174480102382[7] = 0;
   out_2833077174480102382[8] = 0;
   out_2833077174480102382[9] = 0;
   out_2833077174480102382[10] = 0;
   out_2833077174480102382[11] = 0;
   out_2833077174480102382[12] = 0;
   out_2833077174480102382[13] = 0;
   out_2833077174480102382[14] = 1;
   out_2833077174480102382[15] = 0;
   out_2833077174480102382[16] = 0;
   out_2833077174480102382[17] = 0;
}
void h_30(double *state, double *unused, double *out_1957253614532666850) {
   out_1957253614532666850[0] = state[4];
}
void H_30(double *state, double *unused, double *out_3174195709380201036) {
   out_3174195709380201036[0] = 0;
   out_3174195709380201036[1] = 0;
   out_3174195709380201036[2] = 0;
   out_3174195709380201036[3] = 0;
   out_3174195709380201036[4] = 1;
   out_3174195709380201036[5] = 0;
   out_3174195709380201036[6] = 0;
   out_3174195709380201036[7] = 0;
   out_3174195709380201036[8] = 0;
}
void h_26(double *state, double *unused, double *out_4994039665976999535) {
   out_4994039665976999535[0] = state[7];
}
void H_26(double *state, double *unused, double *out_3085640568001103815) {
   out_3085640568001103815[0] = 0;
   out_3085640568001103815[1] = 0;
   out_3085640568001103815[2] = 0;
   out_3085640568001103815[3] = 0;
   out_3085640568001103815[4] = 0;
   out_3085640568001103815[5] = 0;
   out_3085640568001103815[6] = 0;
   out_3085640568001103815[7] = 1;
   out_3085640568001103815[8] = 0;
}
void h_27(double *state, double *unused, double *out_1933982228724480546) {
   out_1933982228724480546[0] = state[3];
}
void H_27(double *state, double *unused, double *out_5397789780564144253) {
   out_5397789780564144253[0] = 0;
   out_5397789780564144253[1] = 0;
   out_5397789780564144253[2] = 0;
   out_5397789780564144253[3] = 1;
   out_5397789780564144253[4] = 0;
   out_5397789780564144253[5] = 0;
   out_5397789780564144253[6] = 0;
   out_5397789780564144253[7] = 0;
   out_5397789780564144253[8] = 0;
}
void h_29(double *state, double *unused, double *out_1013743761631004415) {
   out_1013743761631004415[0] = state[1];
}
void H_29(double *state, double *unused, double *out_3684427053694593220) {
   out_3684427053694593220[0] = 0;
   out_3684427053694593220[1] = 1;
   out_3684427053694593220[2] = 0;
   out_3684427053694593220[3] = 0;
   out_3684427053694593220[4] = 0;
   out_3684427053694593220[5] = 0;
   out_3684427053694593220[6] = 0;
   out_3684427053694593220[7] = 0;
   out_3684427053694593220[8] = 0;
}
void h_28(double *state, double *unused, double *out_4970768280168813231) {
   out_4970768280168813231[0] = state[0];
}
void H_28(double *state, double *unused, double *out_1397971963374937354) {
   out_1397971963374937354[0] = 1;
   out_1397971963374937354[1] = 0;
   out_1397971963374937354[2] = 0;
   out_1397971963374937354[3] = 0;
   out_1397971963374937354[4] = 0;
   out_1397971963374937354[5] = 0;
   out_1397971963374937354[6] = 0;
   out_1397971963374937354[7] = 0;
   out_1397971963374937354[8] = 0;
}
void h_31(double *state, double *unused, double *out_7210849558669832080) {
   out_7210849558669832080[0] = state[8];
}
void H_31(double *state, double *unused, double *out_686508712749912837) {
   out_686508712749912837[0] = 0;
   out_686508712749912837[1] = 0;
   out_686508712749912837[2] = 0;
   out_686508712749912837[3] = 0;
   out_686508712749912837[4] = 0;
   out_686508712749912837[5] = 0;
   out_686508712749912837[6] = 0;
   out_686508712749912837[7] = 0;
   out_686508712749912837[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_7978618377738308997) {
  err_fun(nom_x, delta_x, out_7978618377738308997);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_362826506034361095) {
  inv_err_fun(nom_x, true_x, out_362826506034361095);
}
void car_H_mod_fun(double *state, double *out_4178911389518317557) {
  H_mod_fun(state, out_4178911389518317557);
}
void car_f_fun(double *state, double dt, double *out_6134425896418383353) {
  f_fun(state,  dt, out_6134425896418383353);
}
void car_F_fun(double *state, double dt, double *out_5332552276176153941) {
  F_fun(state,  dt, out_5332552276176153941);
}
void car_h_25(double *state, double *unused, double *out_2537298113400958063) {
  h_25(state, unused, out_2537298113400958063);
}
void car_H_25(double *state, double *unused, double *out_655862750872952409) {
  H_25(state, unused, out_655862750872952409);
}
void car_h_24(double *state, double *unused, double *out_8939941029962228488) {
  h_24(state, unused, out_8939941029962228488);
}
void car_H_24(double *state, double *unused, double *out_2833077174480102382) {
  H_24(state, unused, out_2833077174480102382);
}
void car_h_30(double *state, double *unused, double *out_1957253614532666850) {
  h_30(state, unused, out_1957253614532666850);
}
void car_H_30(double *state, double *unused, double *out_3174195709380201036) {
  H_30(state, unused, out_3174195709380201036);
}
void car_h_26(double *state, double *unused, double *out_4994039665976999535) {
  h_26(state, unused, out_4994039665976999535);
}
void car_H_26(double *state, double *unused, double *out_3085640568001103815) {
  H_26(state, unused, out_3085640568001103815);
}
void car_h_27(double *state, double *unused, double *out_1933982228724480546) {
  h_27(state, unused, out_1933982228724480546);
}
void car_H_27(double *state, double *unused, double *out_5397789780564144253) {
  H_27(state, unused, out_5397789780564144253);
}
void car_h_29(double *state, double *unused, double *out_1013743761631004415) {
  h_29(state, unused, out_1013743761631004415);
}
void car_H_29(double *state, double *unused, double *out_3684427053694593220) {
  H_29(state, unused, out_3684427053694593220);
}
void car_h_28(double *state, double *unused, double *out_4970768280168813231) {
  h_28(state, unused, out_4970768280168813231);
}
void car_H_28(double *state, double *unused, double *out_1397971963374937354) {
  H_28(state, unused, out_1397971963374937354);
}
void car_h_31(double *state, double *unused, double *out_7210849558669832080) {
  h_31(state, unused, out_7210849558669832080);
}
void car_H_31(double *state, double *unused, double *out_686508712749912837) {
  H_31(state, unused, out_686508712749912837);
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
