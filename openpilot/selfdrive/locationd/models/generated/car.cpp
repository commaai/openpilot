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
void err_fun(double *nom_x, double *delta_x, double *out_5017449496784240288) {
   out_5017449496784240288[0] = delta_x[0] + nom_x[0];
   out_5017449496784240288[1] = delta_x[1] + nom_x[1];
   out_5017449496784240288[2] = delta_x[2] + nom_x[2];
   out_5017449496784240288[3] = delta_x[3] + nom_x[3];
   out_5017449496784240288[4] = delta_x[4] + nom_x[4];
   out_5017449496784240288[5] = delta_x[5] + nom_x[5];
   out_5017449496784240288[6] = delta_x[6] + nom_x[6];
   out_5017449496784240288[7] = delta_x[7] + nom_x[7];
   out_5017449496784240288[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_2451179034652824791) {
   out_2451179034652824791[0] = -nom_x[0] + true_x[0];
   out_2451179034652824791[1] = -nom_x[1] + true_x[1];
   out_2451179034652824791[2] = -nom_x[2] + true_x[2];
   out_2451179034652824791[3] = -nom_x[3] + true_x[3];
   out_2451179034652824791[4] = -nom_x[4] + true_x[4];
   out_2451179034652824791[5] = -nom_x[5] + true_x[5];
   out_2451179034652824791[6] = -nom_x[6] + true_x[6];
   out_2451179034652824791[7] = -nom_x[7] + true_x[7];
   out_2451179034652824791[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_5296291963477397402) {
   out_5296291963477397402[0] = 1.0;
   out_5296291963477397402[1] = 0.0;
   out_5296291963477397402[2] = 0.0;
   out_5296291963477397402[3] = 0.0;
   out_5296291963477397402[4] = 0.0;
   out_5296291963477397402[5] = 0.0;
   out_5296291963477397402[6] = 0.0;
   out_5296291963477397402[7] = 0.0;
   out_5296291963477397402[8] = 0.0;
   out_5296291963477397402[9] = 0.0;
   out_5296291963477397402[10] = 1.0;
   out_5296291963477397402[11] = 0.0;
   out_5296291963477397402[12] = 0.0;
   out_5296291963477397402[13] = 0.0;
   out_5296291963477397402[14] = 0.0;
   out_5296291963477397402[15] = 0.0;
   out_5296291963477397402[16] = 0.0;
   out_5296291963477397402[17] = 0.0;
   out_5296291963477397402[18] = 0.0;
   out_5296291963477397402[19] = 0.0;
   out_5296291963477397402[20] = 1.0;
   out_5296291963477397402[21] = 0.0;
   out_5296291963477397402[22] = 0.0;
   out_5296291963477397402[23] = 0.0;
   out_5296291963477397402[24] = 0.0;
   out_5296291963477397402[25] = 0.0;
   out_5296291963477397402[26] = 0.0;
   out_5296291963477397402[27] = 0.0;
   out_5296291963477397402[28] = 0.0;
   out_5296291963477397402[29] = 0.0;
   out_5296291963477397402[30] = 1.0;
   out_5296291963477397402[31] = 0.0;
   out_5296291963477397402[32] = 0.0;
   out_5296291963477397402[33] = 0.0;
   out_5296291963477397402[34] = 0.0;
   out_5296291963477397402[35] = 0.0;
   out_5296291963477397402[36] = 0.0;
   out_5296291963477397402[37] = 0.0;
   out_5296291963477397402[38] = 0.0;
   out_5296291963477397402[39] = 0.0;
   out_5296291963477397402[40] = 1.0;
   out_5296291963477397402[41] = 0.0;
   out_5296291963477397402[42] = 0.0;
   out_5296291963477397402[43] = 0.0;
   out_5296291963477397402[44] = 0.0;
   out_5296291963477397402[45] = 0.0;
   out_5296291963477397402[46] = 0.0;
   out_5296291963477397402[47] = 0.0;
   out_5296291963477397402[48] = 0.0;
   out_5296291963477397402[49] = 0.0;
   out_5296291963477397402[50] = 1.0;
   out_5296291963477397402[51] = 0.0;
   out_5296291963477397402[52] = 0.0;
   out_5296291963477397402[53] = 0.0;
   out_5296291963477397402[54] = 0.0;
   out_5296291963477397402[55] = 0.0;
   out_5296291963477397402[56] = 0.0;
   out_5296291963477397402[57] = 0.0;
   out_5296291963477397402[58] = 0.0;
   out_5296291963477397402[59] = 0.0;
   out_5296291963477397402[60] = 1.0;
   out_5296291963477397402[61] = 0.0;
   out_5296291963477397402[62] = 0.0;
   out_5296291963477397402[63] = 0.0;
   out_5296291963477397402[64] = 0.0;
   out_5296291963477397402[65] = 0.0;
   out_5296291963477397402[66] = 0.0;
   out_5296291963477397402[67] = 0.0;
   out_5296291963477397402[68] = 0.0;
   out_5296291963477397402[69] = 0.0;
   out_5296291963477397402[70] = 1.0;
   out_5296291963477397402[71] = 0.0;
   out_5296291963477397402[72] = 0.0;
   out_5296291963477397402[73] = 0.0;
   out_5296291963477397402[74] = 0.0;
   out_5296291963477397402[75] = 0.0;
   out_5296291963477397402[76] = 0.0;
   out_5296291963477397402[77] = 0.0;
   out_5296291963477397402[78] = 0.0;
   out_5296291963477397402[79] = 0.0;
   out_5296291963477397402[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_6706873069871642970) {
   out_6706873069871642970[0] = state[0];
   out_6706873069871642970[1] = state[1];
   out_6706873069871642970[2] = state[2];
   out_6706873069871642970[3] = state[3];
   out_6706873069871642970[4] = state[4];
   out_6706873069871642970[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_6706873069871642970[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_6706873069871642970[7] = state[7];
   out_6706873069871642970[8] = state[8];
}
void F_fun(double *state, double dt, double *out_5612720312537229209) {
   out_5612720312537229209[0] = 1;
   out_5612720312537229209[1] = 0;
   out_5612720312537229209[2] = 0;
   out_5612720312537229209[3] = 0;
   out_5612720312537229209[4] = 0;
   out_5612720312537229209[5] = 0;
   out_5612720312537229209[6] = 0;
   out_5612720312537229209[7] = 0;
   out_5612720312537229209[8] = 0;
   out_5612720312537229209[9] = 0;
   out_5612720312537229209[10] = 1;
   out_5612720312537229209[11] = 0;
   out_5612720312537229209[12] = 0;
   out_5612720312537229209[13] = 0;
   out_5612720312537229209[14] = 0;
   out_5612720312537229209[15] = 0;
   out_5612720312537229209[16] = 0;
   out_5612720312537229209[17] = 0;
   out_5612720312537229209[18] = 0;
   out_5612720312537229209[19] = 0;
   out_5612720312537229209[20] = 1;
   out_5612720312537229209[21] = 0;
   out_5612720312537229209[22] = 0;
   out_5612720312537229209[23] = 0;
   out_5612720312537229209[24] = 0;
   out_5612720312537229209[25] = 0;
   out_5612720312537229209[26] = 0;
   out_5612720312537229209[27] = 0;
   out_5612720312537229209[28] = 0;
   out_5612720312537229209[29] = 0;
   out_5612720312537229209[30] = 1;
   out_5612720312537229209[31] = 0;
   out_5612720312537229209[32] = 0;
   out_5612720312537229209[33] = 0;
   out_5612720312537229209[34] = 0;
   out_5612720312537229209[35] = 0;
   out_5612720312537229209[36] = 0;
   out_5612720312537229209[37] = 0;
   out_5612720312537229209[38] = 0;
   out_5612720312537229209[39] = 0;
   out_5612720312537229209[40] = 1;
   out_5612720312537229209[41] = 0;
   out_5612720312537229209[42] = 0;
   out_5612720312537229209[43] = 0;
   out_5612720312537229209[44] = 0;
   out_5612720312537229209[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_5612720312537229209[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_5612720312537229209[47] = -dt*stiffness_front*state[0]/state[1];
   out_5612720312537229209[48] = -dt*stiffness_front*state[0]/state[1];
   out_5612720312537229209[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_5612720312537229209[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_5612720312537229209[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_5612720312537229209[52] = dt*stiffness_front*state[0]/state[1];
   out_5612720312537229209[53] = -9.8100000000000005*dt;
   out_5612720312537229209[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_5612720312537229209[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_5612720312537229209[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5612720312537229209[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5612720312537229209[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_5612720312537229209[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_5612720312537229209[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_5612720312537229209[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5612720312537229209[62] = 0;
   out_5612720312537229209[63] = 0;
   out_5612720312537229209[64] = 0;
   out_5612720312537229209[65] = 0;
   out_5612720312537229209[66] = 0;
   out_5612720312537229209[67] = 0;
   out_5612720312537229209[68] = 0;
   out_5612720312537229209[69] = 0;
   out_5612720312537229209[70] = 1;
   out_5612720312537229209[71] = 0;
   out_5612720312537229209[72] = 0;
   out_5612720312537229209[73] = 0;
   out_5612720312537229209[74] = 0;
   out_5612720312537229209[75] = 0;
   out_5612720312537229209[76] = 0;
   out_5612720312537229209[77] = 0;
   out_5612720312537229209[78] = 0;
   out_5612720312537229209[79] = 0;
   out_5612720312537229209[80] = 1;
}
void h_25(double *state, double *unused, double *out_707189013948925693) {
   out_707189013948925693[0] = state[6];
}
void H_25(double *state, double *unused, double *out_5229114077258294409) {
   out_5229114077258294409[0] = 0;
   out_5229114077258294409[1] = 0;
   out_5229114077258294409[2] = 0;
   out_5229114077258294409[3] = 0;
   out_5229114077258294409[4] = 0;
   out_5229114077258294409[5] = 0;
   out_5229114077258294409[6] = 1;
   out_5229114077258294409[7] = 0;
   out_5229114077258294409[8] = 0;
}
void h_24(double *state, double *unused, double *out_5547803032829240038) {
   out_5547803032829240038[0] = state[4];
   out_5547803032829240038[1] = state[5];
}
void H_24(double *state, double *unused, double *out_7401763676263793975) {
   out_7401763676263793975[0] = 0;
   out_7401763676263793975[1] = 0;
   out_7401763676263793975[2] = 0;
   out_7401763676263793975[3] = 0;
   out_7401763676263793975[4] = 1;
   out_7401763676263793975[5] = 0;
   out_7401763676263793975[6] = 0;
   out_7401763676263793975[7] = 0;
   out_7401763676263793975[8] = 0;
   out_7401763676263793975[9] = 0;
   out_7401763676263793975[10] = 0;
   out_7401763676263793975[11] = 0;
   out_7401763676263793975[12] = 0;
   out_7401763676263793975[13] = 0;
   out_7401763676263793975[14] = 1;
   out_7401763676263793975[15] = 0;
   out_7401763676263793975[16] = 0;
   out_7401763676263793975[17] = 0;
}
void h_30(double *state, double *unused, double *out_550002345597796548) {
   out_550002345597796548[0] = state[4];
}
void H_30(double *state, double *unused, double *out_2710781118751045782) {
   out_2710781118751045782[0] = 0;
   out_2710781118751045782[1] = 0;
   out_2710781118751045782[2] = 0;
   out_2710781118751045782[3] = 0;
   out_2710781118751045782[4] = 1;
   out_2710781118751045782[5] = 0;
   out_2710781118751045782[6] = 0;
   out_2710781118751045782[7] = 0;
   out_2710781118751045782[8] = 0;
}
void h_26(double *state, double *unused, double *out_1493512198499458983) {
   out_1493512198499458983[0] = state[7];
}
void H_26(double *state, double *unused, double *out_8970617396132350633) {
   out_8970617396132350633[0] = 0;
   out_8970617396132350633[1] = 0;
   out_8970617396132350633[2] = 0;
   out_8970617396132350633[3] = 0;
   out_8970617396132350633[4] = 0;
   out_8970617396132350633[5] = 0;
   out_8970617396132350633[6] = 0;
   out_8970617396132350633[7] = 1;
   out_8970617396132350633[8] = 0;
}
void h_27(double *state, double *unused, double *out_6727954420479775120) {
   out_6727954420479775120[0] = state[3];
}
void H_27(double *state, double *unused, double *out_487187047567102565) {
   out_487187047567102565[0] = 0;
   out_487187047567102565[1] = 0;
   out_487187047567102565[2] = 0;
   out_487187047567102565[3] = 1;
   out_487187047567102565[4] = 0;
   out_487187047567102565[5] = 0;
   out_487187047567102565[6] = 0;
   out_487187047567102565[7] = 0;
   out_487187047567102565[8] = 0;
}
void h_29(double *state, double *unused, double *out_6452760358195269231) {
   out_6452760358195269231[0] = state[1];
}
void H_29(double *state, double *unused, double *out_2200549774436653598) {
   out_2200549774436653598[0] = 0;
   out_2200549774436653598[1] = 1;
   out_2200549774436653598[2] = 0;
   out_2200549774436653598[3] = 0;
   out_2200549774436653598[4] = 0;
   out_2200549774436653598[5] = 0;
   out_2200549774436653598[6] = 0;
   out_2200549774436653598[7] = 0;
   out_2200549774436653598[8] = 0;
}
void h_28(double *state, double *unused, double *out_7814681068836239447) {
   out_7814681068836239447[0] = state[0];
}
void H_28(double *state, double *unused, double *out_7282948791506184172) {
   out_7282948791506184172[0] = 1;
   out_7282948791506184172[1] = 0;
   out_7282948791506184172[2] = 0;
   out_7282948791506184172[3] = 0;
   out_7282948791506184172[4] = 0;
   out_7282948791506184172[5] = 0;
   out_7282948791506184172[6] = 0;
   out_7282948791506184172[7] = 0;
   out_7282948791506184172[8] = 0;
}
void h_31(double *state, double *unused, double *out_8167747778197814018) {
   out_8167747778197814018[0] = state[8];
}
void H_31(double *state, double *unused, double *out_8849918575343849507) {
   out_8849918575343849507[0] = 0;
   out_8849918575343849507[1] = 0;
   out_8849918575343849507[2] = 0;
   out_8849918575343849507[3] = 0;
   out_8849918575343849507[4] = 0;
   out_8849918575343849507[5] = 0;
   out_8849918575343849507[6] = 0;
   out_8849918575343849507[7] = 0;
   out_8849918575343849507[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_5017449496784240288) {
  err_fun(nom_x, delta_x, out_5017449496784240288);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_2451179034652824791) {
  inv_err_fun(nom_x, true_x, out_2451179034652824791);
}
void car_H_mod_fun(double *state, double *out_5296291963477397402) {
  H_mod_fun(state, out_5296291963477397402);
}
void car_f_fun(double *state, double dt, double *out_6706873069871642970) {
  f_fun(state,  dt, out_6706873069871642970);
}
void car_F_fun(double *state, double dt, double *out_5612720312537229209) {
  F_fun(state,  dt, out_5612720312537229209);
}
void car_h_25(double *state, double *unused, double *out_707189013948925693) {
  h_25(state, unused, out_707189013948925693);
}
void car_H_25(double *state, double *unused, double *out_5229114077258294409) {
  H_25(state, unused, out_5229114077258294409);
}
void car_h_24(double *state, double *unused, double *out_5547803032829240038) {
  h_24(state, unused, out_5547803032829240038);
}
void car_H_24(double *state, double *unused, double *out_7401763676263793975) {
  H_24(state, unused, out_7401763676263793975);
}
void car_h_30(double *state, double *unused, double *out_550002345597796548) {
  h_30(state, unused, out_550002345597796548);
}
void car_H_30(double *state, double *unused, double *out_2710781118751045782) {
  H_30(state, unused, out_2710781118751045782);
}
void car_h_26(double *state, double *unused, double *out_1493512198499458983) {
  h_26(state, unused, out_1493512198499458983);
}
void car_H_26(double *state, double *unused, double *out_8970617396132350633) {
  H_26(state, unused, out_8970617396132350633);
}
void car_h_27(double *state, double *unused, double *out_6727954420479775120) {
  h_27(state, unused, out_6727954420479775120);
}
void car_H_27(double *state, double *unused, double *out_487187047567102565) {
  H_27(state, unused, out_487187047567102565);
}
void car_h_29(double *state, double *unused, double *out_6452760358195269231) {
  h_29(state, unused, out_6452760358195269231);
}
void car_H_29(double *state, double *unused, double *out_2200549774436653598) {
  H_29(state, unused, out_2200549774436653598);
}
void car_h_28(double *state, double *unused, double *out_7814681068836239447) {
  h_28(state, unused, out_7814681068836239447);
}
void car_H_28(double *state, double *unused, double *out_7282948791506184172) {
  H_28(state, unused, out_7282948791506184172);
}
void car_h_31(double *state, double *unused, double *out_8167747778197814018) {
  h_31(state, unused, out_8167747778197814018);
}
void car_H_31(double *state, double *unused, double *out_8849918575343849507) {
  H_31(state, unused, out_8849918575343849507);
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
