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
void err_fun(double *nom_x, double *delta_x, double *out_1489055496564263974) {
   out_1489055496564263974[0] = delta_x[0] + nom_x[0];
   out_1489055496564263974[1] = delta_x[1] + nom_x[1];
   out_1489055496564263974[2] = delta_x[2] + nom_x[2];
   out_1489055496564263974[3] = delta_x[3] + nom_x[3];
   out_1489055496564263974[4] = delta_x[4] + nom_x[4];
   out_1489055496564263974[5] = delta_x[5] + nom_x[5];
   out_1489055496564263974[6] = delta_x[6] + nom_x[6];
   out_1489055496564263974[7] = delta_x[7] + nom_x[7];
   out_1489055496564263974[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_8657221328435077148) {
   out_8657221328435077148[0] = -nom_x[0] + true_x[0];
   out_8657221328435077148[1] = -nom_x[1] + true_x[1];
   out_8657221328435077148[2] = -nom_x[2] + true_x[2];
   out_8657221328435077148[3] = -nom_x[3] + true_x[3];
   out_8657221328435077148[4] = -nom_x[4] + true_x[4];
   out_8657221328435077148[5] = -nom_x[5] + true_x[5];
   out_8657221328435077148[6] = -nom_x[6] + true_x[6];
   out_8657221328435077148[7] = -nom_x[7] + true_x[7];
   out_8657221328435077148[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_8690521283976454454) {
   out_8690521283976454454[0] = 1.0;
   out_8690521283976454454[1] = 0.0;
   out_8690521283976454454[2] = 0.0;
   out_8690521283976454454[3] = 0.0;
   out_8690521283976454454[4] = 0.0;
   out_8690521283976454454[5] = 0.0;
   out_8690521283976454454[6] = 0.0;
   out_8690521283976454454[7] = 0.0;
   out_8690521283976454454[8] = 0.0;
   out_8690521283976454454[9] = 0.0;
   out_8690521283976454454[10] = 1.0;
   out_8690521283976454454[11] = 0.0;
   out_8690521283976454454[12] = 0.0;
   out_8690521283976454454[13] = 0.0;
   out_8690521283976454454[14] = 0.0;
   out_8690521283976454454[15] = 0.0;
   out_8690521283976454454[16] = 0.0;
   out_8690521283976454454[17] = 0.0;
   out_8690521283976454454[18] = 0.0;
   out_8690521283976454454[19] = 0.0;
   out_8690521283976454454[20] = 1.0;
   out_8690521283976454454[21] = 0.0;
   out_8690521283976454454[22] = 0.0;
   out_8690521283976454454[23] = 0.0;
   out_8690521283976454454[24] = 0.0;
   out_8690521283976454454[25] = 0.0;
   out_8690521283976454454[26] = 0.0;
   out_8690521283976454454[27] = 0.0;
   out_8690521283976454454[28] = 0.0;
   out_8690521283976454454[29] = 0.0;
   out_8690521283976454454[30] = 1.0;
   out_8690521283976454454[31] = 0.0;
   out_8690521283976454454[32] = 0.0;
   out_8690521283976454454[33] = 0.0;
   out_8690521283976454454[34] = 0.0;
   out_8690521283976454454[35] = 0.0;
   out_8690521283976454454[36] = 0.0;
   out_8690521283976454454[37] = 0.0;
   out_8690521283976454454[38] = 0.0;
   out_8690521283976454454[39] = 0.0;
   out_8690521283976454454[40] = 1.0;
   out_8690521283976454454[41] = 0.0;
   out_8690521283976454454[42] = 0.0;
   out_8690521283976454454[43] = 0.0;
   out_8690521283976454454[44] = 0.0;
   out_8690521283976454454[45] = 0.0;
   out_8690521283976454454[46] = 0.0;
   out_8690521283976454454[47] = 0.0;
   out_8690521283976454454[48] = 0.0;
   out_8690521283976454454[49] = 0.0;
   out_8690521283976454454[50] = 1.0;
   out_8690521283976454454[51] = 0.0;
   out_8690521283976454454[52] = 0.0;
   out_8690521283976454454[53] = 0.0;
   out_8690521283976454454[54] = 0.0;
   out_8690521283976454454[55] = 0.0;
   out_8690521283976454454[56] = 0.0;
   out_8690521283976454454[57] = 0.0;
   out_8690521283976454454[58] = 0.0;
   out_8690521283976454454[59] = 0.0;
   out_8690521283976454454[60] = 1.0;
   out_8690521283976454454[61] = 0.0;
   out_8690521283976454454[62] = 0.0;
   out_8690521283976454454[63] = 0.0;
   out_8690521283976454454[64] = 0.0;
   out_8690521283976454454[65] = 0.0;
   out_8690521283976454454[66] = 0.0;
   out_8690521283976454454[67] = 0.0;
   out_8690521283976454454[68] = 0.0;
   out_8690521283976454454[69] = 0.0;
   out_8690521283976454454[70] = 1.0;
   out_8690521283976454454[71] = 0.0;
   out_8690521283976454454[72] = 0.0;
   out_8690521283976454454[73] = 0.0;
   out_8690521283976454454[74] = 0.0;
   out_8690521283976454454[75] = 0.0;
   out_8690521283976454454[76] = 0.0;
   out_8690521283976454454[77] = 0.0;
   out_8690521283976454454[78] = 0.0;
   out_8690521283976454454[79] = 0.0;
   out_8690521283976454454[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_1717442555602459788) {
   out_1717442555602459788[0] = state[0];
   out_1717442555602459788[1] = state[1];
   out_1717442555602459788[2] = state[2];
   out_1717442555602459788[3] = state[3];
   out_1717442555602459788[4] = state[4];
   out_1717442555602459788[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_1717442555602459788[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_1717442555602459788[7] = state[7];
   out_1717442555602459788[8] = state[8];
}
void F_fun(double *state, double dt, double *out_5047250212647429382) {
   out_5047250212647429382[0] = 1;
   out_5047250212647429382[1] = 0;
   out_5047250212647429382[2] = 0;
   out_5047250212647429382[3] = 0;
   out_5047250212647429382[4] = 0;
   out_5047250212647429382[5] = 0;
   out_5047250212647429382[6] = 0;
   out_5047250212647429382[7] = 0;
   out_5047250212647429382[8] = 0;
   out_5047250212647429382[9] = 0;
   out_5047250212647429382[10] = 1;
   out_5047250212647429382[11] = 0;
   out_5047250212647429382[12] = 0;
   out_5047250212647429382[13] = 0;
   out_5047250212647429382[14] = 0;
   out_5047250212647429382[15] = 0;
   out_5047250212647429382[16] = 0;
   out_5047250212647429382[17] = 0;
   out_5047250212647429382[18] = 0;
   out_5047250212647429382[19] = 0;
   out_5047250212647429382[20] = 1;
   out_5047250212647429382[21] = 0;
   out_5047250212647429382[22] = 0;
   out_5047250212647429382[23] = 0;
   out_5047250212647429382[24] = 0;
   out_5047250212647429382[25] = 0;
   out_5047250212647429382[26] = 0;
   out_5047250212647429382[27] = 0;
   out_5047250212647429382[28] = 0;
   out_5047250212647429382[29] = 0;
   out_5047250212647429382[30] = 1;
   out_5047250212647429382[31] = 0;
   out_5047250212647429382[32] = 0;
   out_5047250212647429382[33] = 0;
   out_5047250212647429382[34] = 0;
   out_5047250212647429382[35] = 0;
   out_5047250212647429382[36] = 0;
   out_5047250212647429382[37] = 0;
   out_5047250212647429382[38] = 0;
   out_5047250212647429382[39] = 0;
   out_5047250212647429382[40] = 1;
   out_5047250212647429382[41] = 0;
   out_5047250212647429382[42] = 0;
   out_5047250212647429382[43] = 0;
   out_5047250212647429382[44] = 0;
   out_5047250212647429382[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_5047250212647429382[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_5047250212647429382[47] = -dt*stiffness_front*state[0]/state[1];
   out_5047250212647429382[48] = -dt*stiffness_front*state[0]/state[1];
   out_5047250212647429382[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_5047250212647429382[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_5047250212647429382[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_5047250212647429382[52] = dt*stiffness_front*state[0]/state[1];
   out_5047250212647429382[53] = -9.8100000000000005*dt;
   out_5047250212647429382[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_5047250212647429382[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_5047250212647429382[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5047250212647429382[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5047250212647429382[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_5047250212647429382[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_5047250212647429382[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_5047250212647429382[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5047250212647429382[62] = 0;
   out_5047250212647429382[63] = 0;
   out_5047250212647429382[64] = 0;
   out_5047250212647429382[65] = 0;
   out_5047250212647429382[66] = 0;
   out_5047250212647429382[67] = 0;
   out_5047250212647429382[68] = 0;
   out_5047250212647429382[69] = 0;
   out_5047250212647429382[70] = 1;
   out_5047250212647429382[71] = 0;
   out_5047250212647429382[72] = 0;
   out_5047250212647429382[73] = 0;
   out_5047250212647429382[74] = 0;
   out_5047250212647429382[75] = 0;
   out_5047250212647429382[76] = 0;
   out_5047250212647429382[77] = 0;
   out_5047250212647429382[78] = 0;
   out_5047250212647429382[79] = 0;
   out_5047250212647429382[80] = 1;
}
void h_25(double *state, double *unused, double *out_5676642816994517675) {
   out_5676642816994517675[0] = state[6];
}
void H_25(double *state, double *unused, double *out_502666941935782783) {
   out_502666941935782783[0] = 0;
   out_502666941935782783[1] = 0;
   out_502666941935782783[2] = 0;
   out_502666941935782783[3] = 0;
   out_502666941935782783[4] = 0;
   out_502666941935782783[5] = 0;
   out_502666941935782783[6] = 1;
   out_502666941935782783[7] = 0;
   out_502666941935782783[8] = 0;
}
void h_24(double *state, double *unused, double *out_6489047852202482022) {
   out_6489047852202482022[0] = state[4];
   out_6489047852202482022[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2675316540941282349) {
   out_2675316540941282349[0] = 0;
   out_2675316540941282349[1] = 0;
   out_2675316540941282349[2] = 0;
   out_2675316540941282349[3] = 0;
   out_2675316540941282349[4] = 1;
   out_2675316540941282349[5] = 0;
   out_2675316540941282349[6] = 0;
   out_2675316540941282349[7] = 0;
   out_2675316540941282349[8] = 0;
   out_2675316540941282349[9] = 0;
   out_2675316540941282349[10] = 0;
   out_2675316540941282349[11] = 0;
   out_2675316540941282349[12] = 0;
   out_2675316540941282349[13] = 0;
   out_2675316540941282349[14] = 1;
   out_2675316540941282349[15] = 0;
   out_2675316540941282349[16] = 0;
   out_2675316540941282349[17] = 0;
}
void h_30(double *state, double *unused, double *out_8908417780286532289) {
   out_8908417780286532289[0] = state[4];
}
void H_30(double *state, double *unused, double *out_6414023399555833972) {
   out_6414023399555833972[0] = 0;
   out_6414023399555833972[1] = 0;
   out_6414023399555833972[2] = 0;
   out_6414023399555833972[3] = 0;
   out_6414023399555833972[4] = 1;
   out_6414023399555833972[5] = 0;
   out_6414023399555833972[6] = 0;
   out_6414023399555833972[7] = 0;
   out_6414023399555833972[8] = 0;
}
void h_26(double *state, double *unused, double *out_7760637283775276491) {
   out_7760637283775276491[0] = state[7];
}
void H_26(double *state, double *unused, double *out_4244170260809839007) {
   out_4244170260809839007[0] = 0;
   out_4244170260809839007[1] = 0;
   out_4244170260809839007[2] = 0;
   out_4244170260809839007[3] = 0;
   out_4244170260809839007[4] = 0;
   out_4244170260809839007[5] = 0;
   out_4244170260809839007[6] = 0;
   out_4244170260809839007[7] = 1;
   out_4244170260809839007[8] = 0;
}
void h_27(double *state, double *unused, double *out_5230972772058164538) {
   out_5230972772058164538[0] = state[3];
}
void H_27(double *state, double *unused, double *out_4239260087755409061) {
   out_4239260087755409061[0] = 0;
   out_4239260087755409061[1] = 0;
   out_4239260087755409061[2] = 0;
   out_4239260087755409061[3] = 1;
   out_4239260087755409061[4] = 0;
   out_4239260087755409061[5] = 0;
   out_4239260087755409061[6] = 0;
   out_4239260087755409061[7] = 0;
   out_4239260087755409061[8] = 0;
}
void h_29(double *state, double *unused, double *out_8305101895610054772) {
   out_8305101895610054772[0] = state[1];
}
void H_29(double *state, double *unused, double *out_6924254743870226156) {
   out_6924254743870226156[0] = 0;
   out_6924254743870226156[1] = 1;
   out_6924254743870226156[2] = 0;
   out_6924254743870226156[3] = 0;
   out_6924254743870226156[4] = 0;
   out_6924254743870226156[5] = 0;
   out_6924254743870226156[6] = 0;
   out_6924254743870226156[7] = 0;
   out_6924254743870226156[8] = 0;
}
void h_28(double *state, double *unused, double *out_900741996336077831) {
   out_900741996336077831[0] = state[0];
}
void H_28(double *state, double *unused, double *out_2556501656183672546) {
   out_2556501656183672546[0] = 1;
   out_2556501656183672546[1] = 0;
   out_2556501656183672546[2] = 0;
   out_2556501656183672546[3] = 0;
   out_2556501656183672546[4] = 0;
   out_2556501656183672546[5] = 0;
   out_2556501656183672546[6] = 0;
   out_2556501656183672546[7] = 0;
   out_2556501656183672546[8] = 0;
}
void h_31(double *state, double *unused, double *out_5755356940948342006) {
   out_5755356940948342006[0] = state[8];
}
void H_31(double *state, double *unused, double *out_472020980058822355) {
   out_472020980058822355[0] = 0;
   out_472020980058822355[1] = 0;
   out_472020980058822355[2] = 0;
   out_472020980058822355[3] = 0;
   out_472020980058822355[4] = 0;
   out_472020980058822355[5] = 0;
   out_472020980058822355[6] = 0;
   out_472020980058822355[7] = 0;
   out_472020980058822355[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_1489055496564263974) {
  err_fun(nom_x, delta_x, out_1489055496564263974);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_8657221328435077148) {
  inv_err_fun(nom_x, true_x, out_8657221328435077148);
}
void car_H_mod_fun(double *state, double *out_8690521283976454454) {
  H_mod_fun(state, out_8690521283976454454);
}
void car_f_fun(double *state, double dt, double *out_1717442555602459788) {
  f_fun(state,  dt, out_1717442555602459788);
}
void car_F_fun(double *state, double dt, double *out_5047250212647429382) {
  F_fun(state,  dt, out_5047250212647429382);
}
void car_h_25(double *state, double *unused, double *out_5676642816994517675) {
  h_25(state, unused, out_5676642816994517675);
}
void car_H_25(double *state, double *unused, double *out_502666941935782783) {
  H_25(state, unused, out_502666941935782783);
}
void car_h_24(double *state, double *unused, double *out_6489047852202482022) {
  h_24(state, unused, out_6489047852202482022);
}
void car_H_24(double *state, double *unused, double *out_2675316540941282349) {
  H_24(state, unused, out_2675316540941282349);
}
void car_h_30(double *state, double *unused, double *out_8908417780286532289) {
  h_30(state, unused, out_8908417780286532289);
}
void car_H_30(double *state, double *unused, double *out_6414023399555833972) {
  H_30(state, unused, out_6414023399555833972);
}
void car_h_26(double *state, double *unused, double *out_7760637283775276491) {
  h_26(state, unused, out_7760637283775276491);
}
void car_H_26(double *state, double *unused, double *out_4244170260809839007) {
  H_26(state, unused, out_4244170260809839007);
}
void car_h_27(double *state, double *unused, double *out_5230972772058164538) {
  h_27(state, unused, out_5230972772058164538);
}
void car_H_27(double *state, double *unused, double *out_4239260087755409061) {
  H_27(state, unused, out_4239260087755409061);
}
void car_h_29(double *state, double *unused, double *out_8305101895610054772) {
  h_29(state, unused, out_8305101895610054772);
}
void car_H_29(double *state, double *unused, double *out_6924254743870226156) {
  H_29(state, unused, out_6924254743870226156);
}
void car_h_28(double *state, double *unused, double *out_900741996336077831) {
  h_28(state, unused, out_900741996336077831);
}
void car_H_28(double *state, double *unused, double *out_2556501656183672546) {
  H_28(state, unused, out_2556501656183672546);
}
void car_h_31(double *state, double *unused, double *out_5755356940948342006) {
  h_31(state, unused, out_5755356940948342006);
}
void car_H_31(double *state, double *unused, double *out_472020980058822355) {
  H_31(state, unused, out_472020980058822355);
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
