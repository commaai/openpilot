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
void err_fun(double *nom_x, double *delta_x, double *out_6377507153030788492) {
   out_6377507153030788492[0] = delta_x[0] + nom_x[0];
   out_6377507153030788492[1] = delta_x[1] + nom_x[1];
   out_6377507153030788492[2] = delta_x[2] + nom_x[2];
   out_6377507153030788492[3] = delta_x[3] + nom_x[3];
   out_6377507153030788492[4] = delta_x[4] + nom_x[4];
   out_6377507153030788492[5] = delta_x[5] + nom_x[5];
   out_6377507153030788492[6] = delta_x[6] + nom_x[6];
   out_6377507153030788492[7] = delta_x[7] + nom_x[7];
   out_6377507153030788492[8] = delta_x[8] + nom_x[8];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_8246170981831709424) {
   out_8246170981831709424[0] = -nom_x[0] + true_x[0];
   out_8246170981831709424[1] = -nom_x[1] + true_x[1];
   out_8246170981831709424[2] = -nom_x[2] + true_x[2];
   out_8246170981831709424[3] = -nom_x[3] + true_x[3];
   out_8246170981831709424[4] = -nom_x[4] + true_x[4];
   out_8246170981831709424[5] = -nom_x[5] + true_x[5];
   out_8246170981831709424[6] = -nom_x[6] + true_x[6];
   out_8246170981831709424[7] = -nom_x[7] + true_x[7];
   out_8246170981831709424[8] = -nom_x[8] + true_x[8];
}
void H_mod_fun(double *state, double *out_9136762004754008626) {
   out_9136762004754008626[0] = 1.0;
   out_9136762004754008626[1] = 0.0;
   out_9136762004754008626[2] = 0.0;
   out_9136762004754008626[3] = 0.0;
   out_9136762004754008626[4] = 0.0;
   out_9136762004754008626[5] = 0.0;
   out_9136762004754008626[6] = 0.0;
   out_9136762004754008626[7] = 0.0;
   out_9136762004754008626[8] = 0.0;
   out_9136762004754008626[9] = 0.0;
   out_9136762004754008626[10] = 1.0;
   out_9136762004754008626[11] = 0.0;
   out_9136762004754008626[12] = 0.0;
   out_9136762004754008626[13] = 0.0;
   out_9136762004754008626[14] = 0.0;
   out_9136762004754008626[15] = 0.0;
   out_9136762004754008626[16] = 0.0;
   out_9136762004754008626[17] = 0.0;
   out_9136762004754008626[18] = 0.0;
   out_9136762004754008626[19] = 0.0;
   out_9136762004754008626[20] = 1.0;
   out_9136762004754008626[21] = 0.0;
   out_9136762004754008626[22] = 0.0;
   out_9136762004754008626[23] = 0.0;
   out_9136762004754008626[24] = 0.0;
   out_9136762004754008626[25] = 0.0;
   out_9136762004754008626[26] = 0.0;
   out_9136762004754008626[27] = 0.0;
   out_9136762004754008626[28] = 0.0;
   out_9136762004754008626[29] = 0.0;
   out_9136762004754008626[30] = 1.0;
   out_9136762004754008626[31] = 0.0;
   out_9136762004754008626[32] = 0.0;
   out_9136762004754008626[33] = 0.0;
   out_9136762004754008626[34] = 0.0;
   out_9136762004754008626[35] = 0.0;
   out_9136762004754008626[36] = 0.0;
   out_9136762004754008626[37] = 0.0;
   out_9136762004754008626[38] = 0.0;
   out_9136762004754008626[39] = 0.0;
   out_9136762004754008626[40] = 1.0;
   out_9136762004754008626[41] = 0.0;
   out_9136762004754008626[42] = 0.0;
   out_9136762004754008626[43] = 0.0;
   out_9136762004754008626[44] = 0.0;
   out_9136762004754008626[45] = 0.0;
   out_9136762004754008626[46] = 0.0;
   out_9136762004754008626[47] = 0.0;
   out_9136762004754008626[48] = 0.0;
   out_9136762004754008626[49] = 0.0;
   out_9136762004754008626[50] = 1.0;
   out_9136762004754008626[51] = 0.0;
   out_9136762004754008626[52] = 0.0;
   out_9136762004754008626[53] = 0.0;
   out_9136762004754008626[54] = 0.0;
   out_9136762004754008626[55] = 0.0;
   out_9136762004754008626[56] = 0.0;
   out_9136762004754008626[57] = 0.0;
   out_9136762004754008626[58] = 0.0;
   out_9136762004754008626[59] = 0.0;
   out_9136762004754008626[60] = 1.0;
   out_9136762004754008626[61] = 0.0;
   out_9136762004754008626[62] = 0.0;
   out_9136762004754008626[63] = 0.0;
   out_9136762004754008626[64] = 0.0;
   out_9136762004754008626[65] = 0.0;
   out_9136762004754008626[66] = 0.0;
   out_9136762004754008626[67] = 0.0;
   out_9136762004754008626[68] = 0.0;
   out_9136762004754008626[69] = 0.0;
   out_9136762004754008626[70] = 1.0;
   out_9136762004754008626[71] = 0.0;
   out_9136762004754008626[72] = 0.0;
   out_9136762004754008626[73] = 0.0;
   out_9136762004754008626[74] = 0.0;
   out_9136762004754008626[75] = 0.0;
   out_9136762004754008626[76] = 0.0;
   out_9136762004754008626[77] = 0.0;
   out_9136762004754008626[78] = 0.0;
   out_9136762004754008626[79] = 0.0;
   out_9136762004754008626[80] = 1.0;
}
void f_fun(double *state, double dt, double *out_6492863949005180137) {
   out_6492863949005180137[0] = state[0];
   out_6492863949005180137[1] = state[1];
   out_6492863949005180137[2] = state[2];
   out_6492863949005180137[3] = state[3];
   out_6492863949005180137[4] = state[4];
   out_6492863949005180137[5] = dt*(stiffness_front*(-state[2] - state[3] + state[7])*state[0]/state[1] + (-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/state[4] + ((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4])*state[6] - 9.8100000000000005*state[8]) + state[5];
   out_6492863949005180137[6] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*state[4])) + state[6];
   out_6492863949005180137[7] = state[7];
   out_6492863949005180137[8] = state[8];
}
void F_fun(double *state, double dt, double *out_5288182417384106097) {
   out_5288182417384106097[0] = 1;
   out_5288182417384106097[1] = 0;
   out_5288182417384106097[2] = 0;
   out_5288182417384106097[3] = 0;
   out_5288182417384106097[4] = 0;
   out_5288182417384106097[5] = 0;
   out_5288182417384106097[6] = 0;
   out_5288182417384106097[7] = 0;
   out_5288182417384106097[8] = 0;
   out_5288182417384106097[9] = 0;
   out_5288182417384106097[10] = 1;
   out_5288182417384106097[11] = 0;
   out_5288182417384106097[12] = 0;
   out_5288182417384106097[13] = 0;
   out_5288182417384106097[14] = 0;
   out_5288182417384106097[15] = 0;
   out_5288182417384106097[16] = 0;
   out_5288182417384106097[17] = 0;
   out_5288182417384106097[18] = 0;
   out_5288182417384106097[19] = 0;
   out_5288182417384106097[20] = 1;
   out_5288182417384106097[21] = 0;
   out_5288182417384106097[22] = 0;
   out_5288182417384106097[23] = 0;
   out_5288182417384106097[24] = 0;
   out_5288182417384106097[25] = 0;
   out_5288182417384106097[26] = 0;
   out_5288182417384106097[27] = 0;
   out_5288182417384106097[28] = 0;
   out_5288182417384106097[29] = 0;
   out_5288182417384106097[30] = 1;
   out_5288182417384106097[31] = 0;
   out_5288182417384106097[32] = 0;
   out_5288182417384106097[33] = 0;
   out_5288182417384106097[34] = 0;
   out_5288182417384106097[35] = 0;
   out_5288182417384106097[36] = 0;
   out_5288182417384106097[37] = 0;
   out_5288182417384106097[38] = 0;
   out_5288182417384106097[39] = 0;
   out_5288182417384106097[40] = 1;
   out_5288182417384106097[41] = 0;
   out_5288182417384106097[42] = 0;
   out_5288182417384106097[43] = 0;
   out_5288182417384106097[44] = 0;
   out_5288182417384106097[45] = dt*(stiffness_front*(-state[2] - state[3] + state[7])/state[1] + (-stiffness_front - stiffness_rear)*state[5]/state[4] + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[6]/state[4]);
   out_5288182417384106097[46] = -dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/pow(state[1], 2);
   out_5288182417384106097[47] = -dt*stiffness_front*state[0]/state[1];
   out_5288182417384106097[48] = -dt*stiffness_front*state[0]/state[1];
   out_5288182417384106097[49] = dt*(-(-stiffness_front*state[0] - stiffness_rear*state[0])*state[5]/pow(state[4], 2) + (-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/pow(state[4], 2) - 1)*state[6]);
   out_5288182417384106097[50] = dt*(-stiffness_front*state[0] - stiffness_rear*state[0])/state[4] + 1;
   out_5288182417384106097[51] = dt*((-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/state[4] - state[4]);
   out_5288182417384106097[52] = dt*stiffness_front*state[0]/state[1];
   out_5288182417384106097[53] = -9.8100000000000005*dt;
   out_5288182417384106097[54] = dt*(center_to_front*stiffness_front*(-state[2] - state[3] + state[7])/(rotational_inertia*state[1]) + (-center_to_front*stiffness_front + center_to_rear*stiffness_rear)*state[5]/(rotational_inertia*state[4]) + (-pow(center_to_front, 2)*stiffness_front - pow(center_to_rear, 2)*stiffness_rear)*state[6]/(rotational_inertia*state[4]));
   out_5288182417384106097[55] = -center_to_front*dt*stiffness_front*(-state[2] - state[3] + state[7])*state[0]/(rotational_inertia*pow(state[1], 2));
   out_5288182417384106097[56] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5288182417384106097[57] = -center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5288182417384106097[58] = dt*(-(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])*state[5]/(rotational_inertia*pow(state[4], 2)) - (-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])*state[6]/(rotational_inertia*pow(state[4], 2)));
   out_5288182417384106097[59] = dt*(-center_to_front*stiffness_front*state[0] + center_to_rear*stiffness_rear*state[0])/(rotational_inertia*state[4]);
   out_5288182417384106097[60] = dt*(-pow(center_to_front, 2)*stiffness_front*state[0] - pow(center_to_rear, 2)*stiffness_rear*state[0])/(rotational_inertia*state[4]) + 1;
   out_5288182417384106097[61] = center_to_front*dt*stiffness_front*state[0]/(rotational_inertia*state[1]);
   out_5288182417384106097[62] = 0;
   out_5288182417384106097[63] = 0;
   out_5288182417384106097[64] = 0;
   out_5288182417384106097[65] = 0;
   out_5288182417384106097[66] = 0;
   out_5288182417384106097[67] = 0;
   out_5288182417384106097[68] = 0;
   out_5288182417384106097[69] = 0;
   out_5288182417384106097[70] = 1;
   out_5288182417384106097[71] = 0;
   out_5288182417384106097[72] = 0;
   out_5288182417384106097[73] = 0;
   out_5288182417384106097[74] = 0;
   out_5288182417384106097[75] = 0;
   out_5288182417384106097[76] = 0;
   out_5288182417384106097[77] = 0;
   out_5288182417384106097[78] = 0;
   out_5288182417384106097[79] = 0;
   out_5288182417384106097[80] = 1;
}
void h_25(double *state, double *unused, double *out_5616422707825746703) {
   out_5616422707825746703[0] = state[6];
}
void H_25(double *state, double *unused, double *out_56426221158228611) {
   out_56426221158228611[0] = 0;
   out_56426221158228611[1] = 0;
   out_56426221158228611[2] = 0;
   out_56426221158228611[3] = 0;
   out_56426221158228611[4] = 0;
   out_56426221158228611[5] = 0;
   out_56426221158228611[6] = 1;
   out_56426221158228611[7] = 0;
   out_56426221158228611[8] = 0;
}
void h_24(double *state, double *unused, double *out_7274254639294747388) {
   out_7274254639294747388[0] = state[4];
   out_7274254639294747388[1] = state[5];
}
void H_24(double *state, double *unused, double *out_2229075820163728177) {
   out_2229075820163728177[0] = 0;
   out_2229075820163728177[1] = 0;
   out_2229075820163728177[2] = 0;
   out_2229075820163728177[3] = 0;
   out_2229075820163728177[4] = 1;
   out_2229075820163728177[5] = 0;
   out_2229075820163728177[6] = 0;
   out_2229075820163728177[7] = 0;
   out_2229075820163728177[8] = 0;
   out_2229075820163728177[9] = 0;
   out_2229075820163728177[10] = 0;
   out_2229075820163728177[11] = 0;
   out_2229075820163728177[12] = 0;
   out_2229075820163728177[13] = 0;
   out_2229075820163728177[14] = 1;
   out_2229075820163728177[15] = 0;
   out_2229075820163728177[16] = 0;
   out_2229075820163728177[17] = 0;
}
void h_30(double *state, double *unused, double *out_1154412518524604233) {
   out_1154412518524604233[0] = state[4];
}
void H_30(double *state, double *unused, double *out_2461906737349020016) {
   out_2461906737349020016[0] = 0;
   out_2461906737349020016[1] = 0;
   out_2461906737349020016[2] = 0;
   out_2461906737349020016[3] = 0;
   out_2461906737349020016[4] = 1;
   out_2461906737349020016[5] = 0;
   out_2461906737349020016[6] = 0;
   out_2461906737349020016[7] = 0;
   out_2461906737349020016[8] = 0;
}
void h_26(double *state, double *unused, double *out_6156085786185449878) {
   out_6156085786185449878[0] = state[7];
}
void H_26(double *state, double *unused, double *out_3797929540032284835) {
   out_3797929540032284835[0] = 0;
   out_3797929540032284835[1] = 0;
   out_3797929540032284835[2] = 0;
   out_3797929540032284835[3] = 0;
   out_3797929540032284835[4] = 0;
   out_3797929540032284835[5] = 0;
   out_3797929540032284835[6] = 0;
   out_3797929540032284835[7] = 1;
   out_3797929540032284835[8] = 0;
}
void h_27(double *state, double *unused, double *out_7828648098222959268) {
   out_7828648098222959268[0] = state[3];
}
void H_27(double *state, double *unused, double *out_4685500808532963233) {
   out_4685500808532963233[0] = 0;
   out_4685500808532963233[1] = 0;
   out_4685500808532963233[2] = 0;
   out_4685500808532963233[3] = 1;
   out_4685500808532963233[4] = 0;
   out_4685500808532963233[5] = 0;
   out_4685500808532963233[6] = 0;
   out_4685500808532963233[7] = 0;
   out_4685500808532963233[8] = 0;
}
void h_29(double *state, double *unused, double *out_4191198569968936918) {
   out_4191198569968936918[0] = state[1];
}
void H_29(double *state, double *unused, double *out_2972138081663412200) {
   out_2972138081663412200[0] = 0;
   out_2972138081663412200[1] = 1;
   out_2972138081663412200[2] = 0;
   out_2972138081663412200[3] = 0;
   out_2972138081663412200[4] = 0;
   out_2972138081663412200[5] = 0;
   out_2972138081663412200[6] = 0;
   out_2972138081663412200[7] = 0;
   out_2972138081663412200[8] = 0;
}
void h_28(double *state, double *unused, double *out_1036405124591227489) {
   out_1036405124591227489[0] = state[0];
}
void H_28(double *state, double *unused, double *out_2110260935406118374) {
   out_2110260935406118374[0] = 1;
   out_2110260935406118374[1] = 0;
   out_2110260935406118374[2] = 0;
   out_2110260935406118374[3] = 0;
   out_2110260935406118374[4] = 0;
   out_2110260935406118374[5] = 0;
   out_2110260935406118374[6] = 0;
   out_2110260935406118374[7] = 0;
   out_2110260935406118374[8] = 0;
}
void h_31(double *state, double *unused, double *out_2668696717470261742) {
   out_2668696717470261742[0] = state[8];
}
void H_31(double *state, double *unused, double *out_25780259281268183) {
   out_25780259281268183[0] = 0;
   out_25780259281268183[1] = 0;
   out_25780259281268183[2] = 0;
   out_25780259281268183[3] = 0;
   out_25780259281268183[4] = 0;
   out_25780259281268183[5] = 0;
   out_25780259281268183[6] = 0;
   out_25780259281268183[7] = 0;
   out_25780259281268183[8] = 1;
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
void car_err_fun(double *nom_x, double *delta_x, double *out_6377507153030788492) {
  err_fun(nom_x, delta_x, out_6377507153030788492);
}
void car_inv_err_fun(double *nom_x, double *true_x, double *out_8246170981831709424) {
  inv_err_fun(nom_x, true_x, out_8246170981831709424);
}
void car_H_mod_fun(double *state, double *out_9136762004754008626) {
  H_mod_fun(state, out_9136762004754008626);
}
void car_f_fun(double *state, double dt, double *out_6492863949005180137) {
  f_fun(state,  dt, out_6492863949005180137);
}
void car_F_fun(double *state, double dt, double *out_5288182417384106097) {
  F_fun(state,  dt, out_5288182417384106097);
}
void car_h_25(double *state, double *unused, double *out_5616422707825746703) {
  h_25(state, unused, out_5616422707825746703);
}
void car_H_25(double *state, double *unused, double *out_56426221158228611) {
  H_25(state, unused, out_56426221158228611);
}
void car_h_24(double *state, double *unused, double *out_7274254639294747388) {
  h_24(state, unused, out_7274254639294747388);
}
void car_H_24(double *state, double *unused, double *out_2229075820163728177) {
  H_24(state, unused, out_2229075820163728177);
}
void car_h_30(double *state, double *unused, double *out_1154412518524604233) {
  h_30(state, unused, out_1154412518524604233);
}
void car_H_30(double *state, double *unused, double *out_2461906737349020016) {
  H_30(state, unused, out_2461906737349020016);
}
void car_h_26(double *state, double *unused, double *out_6156085786185449878) {
  h_26(state, unused, out_6156085786185449878);
}
void car_H_26(double *state, double *unused, double *out_3797929540032284835) {
  H_26(state, unused, out_3797929540032284835);
}
void car_h_27(double *state, double *unused, double *out_7828648098222959268) {
  h_27(state, unused, out_7828648098222959268);
}
void car_H_27(double *state, double *unused, double *out_4685500808532963233) {
  H_27(state, unused, out_4685500808532963233);
}
void car_h_29(double *state, double *unused, double *out_4191198569968936918) {
  h_29(state, unused, out_4191198569968936918);
}
void car_H_29(double *state, double *unused, double *out_2972138081663412200) {
  H_29(state, unused, out_2972138081663412200);
}
void car_h_28(double *state, double *unused, double *out_1036405124591227489) {
  h_28(state, unused, out_1036405124591227489);
}
void car_H_28(double *state, double *unused, double *out_2110260935406118374) {
  H_28(state, unused, out_2110260935406118374);
}
void car_h_31(double *state, double *unused, double *out_2668696717470261742) {
  h_31(state, unused, out_2668696717470261742);
}
void car_H_31(double *state, double *unused, double *out_25780259281268183) {
  H_31(state, unused, out_25780259281268183);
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
