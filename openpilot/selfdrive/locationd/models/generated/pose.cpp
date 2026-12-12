#include "pose.h"

namespace {
#define DIM 18
#define EDIM 18
#define MEDIM 18
typedef void (*Hfun)(double *, double *, double *);
const static double MAHA_THRESH_4 = 7.814727903251177;
const static double MAHA_THRESH_10 = 7.814727903251177;
const static double MAHA_THRESH_13 = 7.814727903251177;
const static double MAHA_THRESH_14 = 7.814727903251177;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_325550893783355094) {
   out_325550893783355094[0] = delta_x[0] + nom_x[0];
   out_325550893783355094[1] = delta_x[1] + nom_x[1];
   out_325550893783355094[2] = delta_x[2] + nom_x[2];
   out_325550893783355094[3] = delta_x[3] + nom_x[3];
   out_325550893783355094[4] = delta_x[4] + nom_x[4];
   out_325550893783355094[5] = delta_x[5] + nom_x[5];
   out_325550893783355094[6] = delta_x[6] + nom_x[6];
   out_325550893783355094[7] = delta_x[7] + nom_x[7];
   out_325550893783355094[8] = delta_x[8] + nom_x[8];
   out_325550893783355094[9] = delta_x[9] + nom_x[9];
   out_325550893783355094[10] = delta_x[10] + nom_x[10];
   out_325550893783355094[11] = delta_x[11] + nom_x[11];
   out_325550893783355094[12] = delta_x[12] + nom_x[12];
   out_325550893783355094[13] = delta_x[13] + nom_x[13];
   out_325550893783355094[14] = delta_x[14] + nom_x[14];
   out_325550893783355094[15] = delta_x[15] + nom_x[15];
   out_325550893783355094[16] = delta_x[16] + nom_x[16];
   out_325550893783355094[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_8957447558200098201) {
   out_8957447558200098201[0] = -nom_x[0] + true_x[0];
   out_8957447558200098201[1] = -nom_x[1] + true_x[1];
   out_8957447558200098201[2] = -nom_x[2] + true_x[2];
   out_8957447558200098201[3] = -nom_x[3] + true_x[3];
   out_8957447558200098201[4] = -nom_x[4] + true_x[4];
   out_8957447558200098201[5] = -nom_x[5] + true_x[5];
   out_8957447558200098201[6] = -nom_x[6] + true_x[6];
   out_8957447558200098201[7] = -nom_x[7] + true_x[7];
   out_8957447558200098201[8] = -nom_x[8] + true_x[8];
   out_8957447558200098201[9] = -nom_x[9] + true_x[9];
   out_8957447558200098201[10] = -nom_x[10] + true_x[10];
   out_8957447558200098201[11] = -nom_x[11] + true_x[11];
   out_8957447558200098201[12] = -nom_x[12] + true_x[12];
   out_8957447558200098201[13] = -nom_x[13] + true_x[13];
   out_8957447558200098201[14] = -nom_x[14] + true_x[14];
   out_8957447558200098201[15] = -nom_x[15] + true_x[15];
   out_8957447558200098201[16] = -nom_x[16] + true_x[16];
   out_8957447558200098201[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4068003779822665626) {
   out_4068003779822665626[0] = 1.0;
   out_4068003779822665626[1] = 0.0;
   out_4068003779822665626[2] = 0.0;
   out_4068003779822665626[3] = 0.0;
   out_4068003779822665626[4] = 0.0;
   out_4068003779822665626[5] = 0.0;
   out_4068003779822665626[6] = 0.0;
   out_4068003779822665626[7] = 0.0;
   out_4068003779822665626[8] = 0.0;
   out_4068003779822665626[9] = 0.0;
   out_4068003779822665626[10] = 0.0;
   out_4068003779822665626[11] = 0.0;
   out_4068003779822665626[12] = 0.0;
   out_4068003779822665626[13] = 0.0;
   out_4068003779822665626[14] = 0.0;
   out_4068003779822665626[15] = 0.0;
   out_4068003779822665626[16] = 0.0;
   out_4068003779822665626[17] = 0.0;
   out_4068003779822665626[18] = 0.0;
   out_4068003779822665626[19] = 1.0;
   out_4068003779822665626[20] = 0.0;
   out_4068003779822665626[21] = 0.0;
   out_4068003779822665626[22] = 0.0;
   out_4068003779822665626[23] = 0.0;
   out_4068003779822665626[24] = 0.0;
   out_4068003779822665626[25] = 0.0;
   out_4068003779822665626[26] = 0.0;
   out_4068003779822665626[27] = 0.0;
   out_4068003779822665626[28] = 0.0;
   out_4068003779822665626[29] = 0.0;
   out_4068003779822665626[30] = 0.0;
   out_4068003779822665626[31] = 0.0;
   out_4068003779822665626[32] = 0.0;
   out_4068003779822665626[33] = 0.0;
   out_4068003779822665626[34] = 0.0;
   out_4068003779822665626[35] = 0.0;
   out_4068003779822665626[36] = 0.0;
   out_4068003779822665626[37] = 0.0;
   out_4068003779822665626[38] = 1.0;
   out_4068003779822665626[39] = 0.0;
   out_4068003779822665626[40] = 0.0;
   out_4068003779822665626[41] = 0.0;
   out_4068003779822665626[42] = 0.0;
   out_4068003779822665626[43] = 0.0;
   out_4068003779822665626[44] = 0.0;
   out_4068003779822665626[45] = 0.0;
   out_4068003779822665626[46] = 0.0;
   out_4068003779822665626[47] = 0.0;
   out_4068003779822665626[48] = 0.0;
   out_4068003779822665626[49] = 0.0;
   out_4068003779822665626[50] = 0.0;
   out_4068003779822665626[51] = 0.0;
   out_4068003779822665626[52] = 0.0;
   out_4068003779822665626[53] = 0.0;
   out_4068003779822665626[54] = 0.0;
   out_4068003779822665626[55] = 0.0;
   out_4068003779822665626[56] = 0.0;
   out_4068003779822665626[57] = 1.0;
   out_4068003779822665626[58] = 0.0;
   out_4068003779822665626[59] = 0.0;
   out_4068003779822665626[60] = 0.0;
   out_4068003779822665626[61] = 0.0;
   out_4068003779822665626[62] = 0.0;
   out_4068003779822665626[63] = 0.0;
   out_4068003779822665626[64] = 0.0;
   out_4068003779822665626[65] = 0.0;
   out_4068003779822665626[66] = 0.0;
   out_4068003779822665626[67] = 0.0;
   out_4068003779822665626[68] = 0.0;
   out_4068003779822665626[69] = 0.0;
   out_4068003779822665626[70] = 0.0;
   out_4068003779822665626[71] = 0.0;
   out_4068003779822665626[72] = 0.0;
   out_4068003779822665626[73] = 0.0;
   out_4068003779822665626[74] = 0.0;
   out_4068003779822665626[75] = 0.0;
   out_4068003779822665626[76] = 1.0;
   out_4068003779822665626[77] = 0.0;
   out_4068003779822665626[78] = 0.0;
   out_4068003779822665626[79] = 0.0;
   out_4068003779822665626[80] = 0.0;
   out_4068003779822665626[81] = 0.0;
   out_4068003779822665626[82] = 0.0;
   out_4068003779822665626[83] = 0.0;
   out_4068003779822665626[84] = 0.0;
   out_4068003779822665626[85] = 0.0;
   out_4068003779822665626[86] = 0.0;
   out_4068003779822665626[87] = 0.0;
   out_4068003779822665626[88] = 0.0;
   out_4068003779822665626[89] = 0.0;
   out_4068003779822665626[90] = 0.0;
   out_4068003779822665626[91] = 0.0;
   out_4068003779822665626[92] = 0.0;
   out_4068003779822665626[93] = 0.0;
   out_4068003779822665626[94] = 0.0;
   out_4068003779822665626[95] = 1.0;
   out_4068003779822665626[96] = 0.0;
   out_4068003779822665626[97] = 0.0;
   out_4068003779822665626[98] = 0.0;
   out_4068003779822665626[99] = 0.0;
   out_4068003779822665626[100] = 0.0;
   out_4068003779822665626[101] = 0.0;
   out_4068003779822665626[102] = 0.0;
   out_4068003779822665626[103] = 0.0;
   out_4068003779822665626[104] = 0.0;
   out_4068003779822665626[105] = 0.0;
   out_4068003779822665626[106] = 0.0;
   out_4068003779822665626[107] = 0.0;
   out_4068003779822665626[108] = 0.0;
   out_4068003779822665626[109] = 0.0;
   out_4068003779822665626[110] = 0.0;
   out_4068003779822665626[111] = 0.0;
   out_4068003779822665626[112] = 0.0;
   out_4068003779822665626[113] = 0.0;
   out_4068003779822665626[114] = 1.0;
   out_4068003779822665626[115] = 0.0;
   out_4068003779822665626[116] = 0.0;
   out_4068003779822665626[117] = 0.0;
   out_4068003779822665626[118] = 0.0;
   out_4068003779822665626[119] = 0.0;
   out_4068003779822665626[120] = 0.0;
   out_4068003779822665626[121] = 0.0;
   out_4068003779822665626[122] = 0.0;
   out_4068003779822665626[123] = 0.0;
   out_4068003779822665626[124] = 0.0;
   out_4068003779822665626[125] = 0.0;
   out_4068003779822665626[126] = 0.0;
   out_4068003779822665626[127] = 0.0;
   out_4068003779822665626[128] = 0.0;
   out_4068003779822665626[129] = 0.0;
   out_4068003779822665626[130] = 0.0;
   out_4068003779822665626[131] = 0.0;
   out_4068003779822665626[132] = 0.0;
   out_4068003779822665626[133] = 1.0;
   out_4068003779822665626[134] = 0.0;
   out_4068003779822665626[135] = 0.0;
   out_4068003779822665626[136] = 0.0;
   out_4068003779822665626[137] = 0.0;
   out_4068003779822665626[138] = 0.0;
   out_4068003779822665626[139] = 0.0;
   out_4068003779822665626[140] = 0.0;
   out_4068003779822665626[141] = 0.0;
   out_4068003779822665626[142] = 0.0;
   out_4068003779822665626[143] = 0.0;
   out_4068003779822665626[144] = 0.0;
   out_4068003779822665626[145] = 0.0;
   out_4068003779822665626[146] = 0.0;
   out_4068003779822665626[147] = 0.0;
   out_4068003779822665626[148] = 0.0;
   out_4068003779822665626[149] = 0.0;
   out_4068003779822665626[150] = 0.0;
   out_4068003779822665626[151] = 0.0;
   out_4068003779822665626[152] = 1.0;
   out_4068003779822665626[153] = 0.0;
   out_4068003779822665626[154] = 0.0;
   out_4068003779822665626[155] = 0.0;
   out_4068003779822665626[156] = 0.0;
   out_4068003779822665626[157] = 0.0;
   out_4068003779822665626[158] = 0.0;
   out_4068003779822665626[159] = 0.0;
   out_4068003779822665626[160] = 0.0;
   out_4068003779822665626[161] = 0.0;
   out_4068003779822665626[162] = 0.0;
   out_4068003779822665626[163] = 0.0;
   out_4068003779822665626[164] = 0.0;
   out_4068003779822665626[165] = 0.0;
   out_4068003779822665626[166] = 0.0;
   out_4068003779822665626[167] = 0.0;
   out_4068003779822665626[168] = 0.0;
   out_4068003779822665626[169] = 0.0;
   out_4068003779822665626[170] = 0.0;
   out_4068003779822665626[171] = 1.0;
   out_4068003779822665626[172] = 0.0;
   out_4068003779822665626[173] = 0.0;
   out_4068003779822665626[174] = 0.0;
   out_4068003779822665626[175] = 0.0;
   out_4068003779822665626[176] = 0.0;
   out_4068003779822665626[177] = 0.0;
   out_4068003779822665626[178] = 0.0;
   out_4068003779822665626[179] = 0.0;
   out_4068003779822665626[180] = 0.0;
   out_4068003779822665626[181] = 0.0;
   out_4068003779822665626[182] = 0.0;
   out_4068003779822665626[183] = 0.0;
   out_4068003779822665626[184] = 0.0;
   out_4068003779822665626[185] = 0.0;
   out_4068003779822665626[186] = 0.0;
   out_4068003779822665626[187] = 0.0;
   out_4068003779822665626[188] = 0.0;
   out_4068003779822665626[189] = 0.0;
   out_4068003779822665626[190] = 1.0;
   out_4068003779822665626[191] = 0.0;
   out_4068003779822665626[192] = 0.0;
   out_4068003779822665626[193] = 0.0;
   out_4068003779822665626[194] = 0.0;
   out_4068003779822665626[195] = 0.0;
   out_4068003779822665626[196] = 0.0;
   out_4068003779822665626[197] = 0.0;
   out_4068003779822665626[198] = 0.0;
   out_4068003779822665626[199] = 0.0;
   out_4068003779822665626[200] = 0.0;
   out_4068003779822665626[201] = 0.0;
   out_4068003779822665626[202] = 0.0;
   out_4068003779822665626[203] = 0.0;
   out_4068003779822665626[204] = 0.0;
   out_4068003779822665626[205] = 0.0;
   out_4068003779822665626[206] = 0.0;
   out_4068003779822665626[207] = 0.0;
   out_4068003779822665626[208] = 0.0;
   out_4068003779822665626[209] = 1.0;
   out_4068003779822665626[210] = 0.0;
   out_4068003779822665626[211] = 0.0;
   out_4068003779822665626[212] = 0.0;
   out_4068003779822665626[213] = 0.0;
   out_4068003779822665626[214] = 0.0;
   out_4068003779822665626[215] = 0.0;
   out_4068003779822665626[216] = 0.0;
   out_4068003779822665626[217] = 0.0;
   out_4068003779822665626[218] = 0.0;
   out_4068003779822665626[219] = 0.0;
   out_4068003779822665626[220] = 0.0;
   out_4068003779822665626[221] = 0.0;
   out_4068003779822665626[222] = 0.0;
   out_4068003779822665626[223] = 0.0;
   out_4068003779822665626[224] = 0.0;
   out_4068003779822665626[225] = 0.0;
   out_4068003779822665626[226] = 0.0;
   out_4068003779822665626[227] = 0.0;
   out_4068003779822665626[228] = 1.0;
   out_4068003779822665626[229] = 0.0;
   out_4068003779822665626[230] = 0.0;
   out_4068003779822665626[231] = 0.0;
   out_4068003779822665626[232] = 0.0;
   out_4068003779822665626[233] = 0.0;
   out_4068003779822665626[234] = 0.0;
   out_4068003779822665626[235] = 0.0;
   out_4068003779822665626[236] = 0.0;
   out_4068003779822665626[237] = 0.0;
   out_4068003779822665626[238] = 0.0;
   out_4068003779822665626[239] = 0.0;
   out_4068003779822665626[240] = 0.0;
   out_4068003779822665626[241] = 0.0;
   out_4068003779822665626[242] = 0.0;
   out_4068003779822665626[243] = 0.0;
   out_4068003779822665626[244] = 0.0;
   out_4068003779822665626[245] = 0.0;
   out_4068003779822665626[246] = 0.0;
   out_4068003779822665626[247] = 1.0;
   out_4068003779822665626[248] = 0.0;
   out_4068003779822665626[249] = 0.0;
   out_4068003779822665626[250] = 0.0;
   out_4068003779822665626[251] = 0.0;
   out_4068003779822665626[252] = 0.0;
   out_4068003779822665626[253] = 0.0;
   out_4068003779822665626[254] = 0.0;
   out_4068003779822665626[255] = 0.0;
   out_4068003779822665626[256] = 0.0;
   out_4068003779822665626[257] = 0.0;
   out_4068003779822665626[258] = 0.0;
   out_4068003779822665626[259] = 0.0;
   out_4068003779822665626[260] = 0.0;
   out_4068003779822665626[261] = 0.0;
   out_4068003779822665626[262] = 0.0;
   out_4068003779822665626[263] = 0.0;
   out_4068003779822665626[264] = 0.0;
   out_4068003779822665626[265] = 0.0;
   out_4068003779822665626[266] = 1.0;
   out_4068003779822665626[267] = 0.0;
   out_4068003779822665626[268] = 0.0;
   out_4068003779822665626[269] = 0.0;
   out_4068003779822665626[270] = 0.0;
   out_4068003779822665626[271] = 0.0;
   out_4068003779822665626[272] = 0.0;
   out_4068003779822665626[273] = 0.0;
   out_4068003779822665626[274] = 0.0;
   out_4068003779822665626[275] = 0.0;
   out_4068003779822665626[276] = 0.0;
   out_4068003779822665626[277] = 0.0;
   out_4068003779822665626[278] = 0.0;
   out_4068003779822665626[279] = 0.0;
   out_4068003779822665626[280] = 0.0;
   out_4068003779822665626[281] = 0.0;
   out_4068003779822665626[282] = 0.0;
   out_4068003779822665626[283] = 0.0;
   out_4068003779822665626[284] = 0.0;
   out_4068003779822665626[285] = 1.0;
   out_4068003779822665626[286] = 0.0;
   out_4068003779822665626[287] = 0.0;
   out_4068003779822665626[288] = 0.0;
   out_4068003779822665626[289] = 0.0;
   out_4068003779822665626[290] = 0.0;
   out_4068003779822665626[291] = 0.0;
   out_4068003779822665626[292] = 0.0;
   out_4068003779822665626[293] = 0.0;
   out_4068003779822665626[294] = 0.0;
   out_4068003779822665626[295] = 0.0;
   out_4068003779822665626[296] = 0.0;
   out_4068003779822665626[297] = 0.0;
   out_4068003779822665626[298] = 0.0;
   out_4068003779822665626[299] = 0.0;
   out_4068003779822665626[300] = 0.0;
   out_4068003779822665626[301] = 0.0;
   out_4068003779822665626[302] = 0.0;
   out_4068003779822665626[303] = 0.0;
   out_4068003779822665626[304] = 1.0;
   out_4068003779822665626[305] = 0.0;
   out_4068003779822665626[306] = 0.0;
   out_4068003779822665626[307] = 0.0;
   out_4068003779822665626[308] = 0.0;
   out_4068003779822665626[309] = 0.0;
   out_4068003779822665626[310] = 0.0;
   out_4068003779822665626[311] = 0.0;
   out_4068003779822665626[312] = 0.0;
   out_4068003779822665626[313] = 0.0;
   out_4068003779822665626[314] = 0.0;
   out_4068003779822665626[315] = 0.0;
   out_4068003779822665626[316] = 0.0;
   out_4068003779822665626[317] = 0.0;
   out_4068003779822665626[318] = 0.0;
   out_4068003779822665626[319] = 0.0;
   out_4068003779822665626[320] = 0.0;
   out_4068003779822665626[321] = 0.0;
   out_4068003779822665626[322] = 0.0;
   out_4068003779822665626[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_3064041070379260471) {
   out_3064041070379260471[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_3064041070379260471[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_3064041070379260471[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_3064041070379260471[3] = dt*state[12] + state[3];
   out_3064041070379260471[4] = dt*state[13] + state[4];
   out_3064041070379260471[5] = dt*state[14] + state[5];
   out_3064041070379260471[6] = state[6];
   out_3064041070379260471[7] = state[7];
   out_3064041070379260471[8] = state[8];
   out_3064041070379260471[9] = state[9];
   out_3064041070379260471[10] = state[10];
   out_3064041070379260471[11] = state[11];
   out_3064041070379260471[12] = state[12];
   out_3064041070379260471[13] = state[13];
   out_3064041070379260471[14] = state[14];
   out_3064041070379260471[15] = state[15];
   out_3064041070379260471[16] = state[16];
   out_3064041070379260471[17] = state[17];
}
void F_fun(double *state, double dt, double *out_4713466955896883052) {
   out_4713466955896883052[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_4713466955896883052[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_4713466955896883052[2] = 0;
   out_4713466955896883052[3] = 0;
   out_4713466955896883052[4] = 0;
   out_4713466955896883052[5] = 0;
   out_4713466955896883052[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_4713466955896883052[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_4713466955896883052[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_4713466955896883052[9] = 0;
   out_4713466955896883052[10] = 0;
   out_4713466955896883052[11] = 0;
   out_4713466955896883052[12] = 0;
   out_4713466955896883052[13] = 0;
   out_4713466955896883052[14] = 0;
   out_4713466955896883052[15] = 0;
   out_4713466955896883052[16] = 0;
   out_4713466955896883052[17] = 0;
   out_4713466955896883052[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_4713466955896883052[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_4713466955896883052[20] = 0;
   out_4713466955896883052[21] = 0;
   out_4713466955896883052[22] = 0;
   out_4713466955896883052[23] = 0;
   out_4713466955896883052[24] = 0;
   out_4713466955896883052[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_4713466955896883052[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_4713466955896883052[27] = 0;
   out_4713466955896883052[28] = 0;
   out_4713466955896883052[29] = 0;
   out_4713466955896883052[30] = 0;
   out_4713466955896883052[31] = 0;
   out_4713466955896883052[32] = 0;
   out_4713466955896883052[33] = 0;
   out_4713466955896883052[34] = 0;
   out_4713466955896883052[35] = 0;
   out_4713466955896883052[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_4713466955896883052[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_4713466955896883052[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_4713466955896883052[39] = 0;
   out_4713466955896883052[40] = 0;
   out_4713466955896883052[41] = 0;
   out_4713466955896883052[42] = 0;
   out_4713466955896883052[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_4713466955896883052[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_4713466955896883052[45] = 0;
   out_4713466955896883052[46] = 0;
   out_4713466955896883052[47] = 0;
   out_4713466955896883052[48] = 0;
   out_4713466955896883052[49] = 0;
   out_4713466955896883052[50] = 0;
   out_4713466955896883052[51] = 0;
   out_4713466955896883052[52] = 0;
   out_4713466955896883052[53] = 0;
   out_4713466955896883052[54] = 0;
   out_4713466955896883052[55] = 0;
   out_4713466955896883052[56] = 0;
   out_4713466955896883052[57] = 1;
   out_4713466955896883052[58] = 0;
   out_4713466955896883052[59] = 0;
   out_4713466955896883052[60] = 0;
   out_4713466955896883052[61] = 0;
   out_4713466955896883052[62] = 0;
   out_4713466955896883052[63] = 0;
   out_4713466955896883052[64] = 0;
   out_4713466955896883052[65] = 0;
   out_4713466955896883052[66] = dt;
   out_4713466955896883052[67] = 0;
   out_4713466955896883052[68] = 0;
   out_4713466955896883052[69] = 0;
   out_4713466955896883052[70] = 0;
   out_4713466955896883052[71] = 0;
   out_4713466955896883052[72] = 0;
   out_4713466955896883052[73] = 0;
   out_4713466955896883052[74] = 0;
   out_4713466955896883052[75] = 0;
   out_4713466955896883052[76] = 1;
   out_4713466955896883052[77] = 0;
   out_4713466955896883052[78] = 0;
   out_4713466955896883052[79] = 0;
   out_4713466955896883052[80] = 0;
   out_4713466955896883052[81] = 0;
   out_4713466955896883052[82] = 0;
   out_4713466955896883052[83] = 0;
   out_4713466955896883052[84] = 0;
   out_4713466955896883052[85] = dt;
   out_4713466955896883052[86] = 0;
   out_4713466955896883052[87] = 0;
   out_4713466955896883052[88] = 0;
   out_4713466955896883052[89] = 0;
   out_4713466955896883052[90] = 0;
   out_4713466955896883052[91] = 0;
   out_4713466955896883052[92] = 0;
   out_4713466955896883052[93] = 0;
   out_4713466955896883052[94] = 0;
   out_4713466955896883052[95] = 1;
   out_4713466955896883052[96] = 0;
   out_4713466955896883052[97] = 0;
   out_4713466955896883052[98] = 0;
   out_4713466955896883052[99] = 0;
   out_4713466955896883052[100] = 0;
   out_4713466955896883052[101] = 0;
   out_4713466955896883052[102] = 0;
   out_4713466955896883052[103] = 0;
   out_4713466955896883052[104] = dt;
   out_4713466955896883052[105] = 0;
   out_4713466955896883052[106] = 0;
   out_4713466955896883052[107] = 0;
   out_4713466955896883052[108] = 0;
   out_4713466955896883052[109] = 0;
   out_4713466955896883052[110] = 0;
   out_4713466955896883052[111] = 0;
   out_4713466955896883052[112] = 0;
   out_4713466955896883052[113] = 0;
   out_4713466955896883052[114] = 1;
   out_4713466955896883052[115] = 0;
   out_4713466955896883052[116] = 0;
   out_4713466955896883052[117] = 0;
   out_4713466955896883052[118] = 0;
   out_4713466955896883052[119] = 0;
   out_4713466955896883052[120] = 0;
   out_4713466955896883052[121] = 0;
   out_4713466955896883052[122] = 0;
   out_4713466955896883052[123] = 0;
   out_4713466955896883052[124] = 0;
   out_4713466955896883052[125] = 0;
   out_4713466955896883052[126] = 0;
   out_4713466955896883052[127] = 0;
   out_4713466955896883052[128] = 0;
   out_4713466955896883052[129] = 0;
   out_4713466955896883052[130] = 0;
   out_4713466955896883052[131] = 0;
   out_4713466955896883052[132] = 0;
   out_4713466955896883052[133] = 1;
   out_4713466955896883052[134] = 0;
   out_4713466955896883052[135] = 0;
   out_4713466955896883052[136] = 0;
   out_4713466955896883052[137] = 0;
   out_4713466955896883052[138] = 0;
   out_4713466955896883052[139] = 0;
   out_4713466955896883052[140] = 0;
   out_4713466955896883052[141] = 0;
   out_4713466955896883052[142] = 0;
   out_4713466955896883052[143] = 0;
   out_4713466955896883052[144] = 0;
   out_4713466955896883052[145] = 0;
   out_4713466955896883052[146] = 0;
   out_4713466955896883052[147] = 0;
   out_4713466955896883052[148] = 0;
   out_4713466955896883052[149] = 0;
   out_4713466955896883052[150] = 0;
   out_4713466955896883052[151] = 0;
   out_4713466955896883052[152] = 1;
   out_4713466955896883052[153] = 0;
   out_4713466955896883052[154] = 0;
   out_4713466955896883052[155] = 0;
   out_4713466955896883052[156] = 0;
   out_4713466955896883052[157] = 0;
   out_4713466955896883052[158] = 0;
   out_4713466955896883052[159] = 0;
   out_4713466955896883052[160] = 0;
   out_4713466955896883052[161] = 0;
   out_4713466955896883052[162] = 0;
   out_4713466955896883052[163] = 0;
   out_4713466955896883052[164] = 0;
   out_4713466955896883052[165] = 0;
   out_4713466955896883052[166] = 0;
   out_4713466955896883052[167] = 0;
   out_4713466955896883052[168] = 0;
   out_4713466955896883052[169] = 0;
   out_4713466955896883052[170] = 0;
   out_4713466955896883052[171] = 1;
   out_4713466955896883052[172] = 0;
   out_4713466955896883052[173] = 0;
   out_4713466955896883052[174] = 0;
   out_4713466955896883052[175] = 0;
   out_4713466955896883052[176] = 0;
   out_4713466955896883052[177] = 0;
   out_4713466955896883052[178] = 0;
   out_4713466955896883052[179] = 0;
   out_4713466955896883052[180] = 0;
   out_4713466955896883052[181] = 0;
   out_4713466955896883052[182] = 0;
   out_4713466955896883052[183] = 0;
   out_4713466955896883052[184] = 0;
   out_4713466955896883052[185] = 0;
   out_4713466955896883052[186] = 0;
   out_4713466955896883052[187] = 0;
   out_4713466955896883052[188] = 0;
   out_4713466955896883052[189] = 0;
   out_4713466955896883052[190] = 1;
   out_4713466955896883052[191] = 0;
   out_4713466955896883052[192] = 0;
   out_4713466955896883052[193] = 0;
   out_4713466955896883052[194] = 0;
   out_4713466955896883052[195] = 0;
   out_4713466955896883052[196] = 0;
   out_4713466955896883052[197] = 0;
   out_4713466955896883052[198] = 0;
   out_4713466955896883052[199] = 0;
   out_4713466955896883052[200] = 0;
   out_4713466955896883052[201] = 0;
   out_4713466955896883052[202] = 0;
   out_4713466955896883052[203] = 0;
   out_4713466955896883052[204] = 0;
   out_4713466955896883052[205] = 0;
   out_4713466955896883052[206] = 0;
   out_4713466955896883052[207] = 0;
   out_4713466955896883052[208] = 0;
   out_4713466955896883052[209] = 1;
   out_4713466955896883052[210] = 0;
   out_4713466955896883052[211] = 0;
   out_4713466955896883052[212] = 0;
   out_4713466955896883052[213] = 0;
   out_4713466955896883052[214] = 0;
   out_4713466955896883052[215] = 0;
   out_4713466955896883052[216] = 0;
   out_4713466955896883052[217] = 0;
   out_4713466955896883052[218] = 0;
   out_4713466955896883052[219] = 0;
   out_4713466955896883052[220] = 0;
   out_4713466955896883052[221] = 0;
   out_4713466955896883052[222] = 0;
   out_4713466955896883052[223] = 0;
   out_4713466955896883052[224] = 0;
   out_4713466955896883052[225] = 0;
   out_4713466955896883052[226] = 0;
   out_4713466955896883052[227] = 0;
   out_4713466955896883052[228] = 1;
   out_4713466955896883052[229] = 0;
   out_4713466955896883052[230] = 0;
   out_4713466955896883052[231] = 0;
   out_4713466955896883052[232] = 0;
   out_4713466955896883052[233] = 0;
   out_4713466955896883052[234] = 0;
   out_4713466955896883052[235] = 0;
   out_4713466955896883052[236] = 0;
   out_4713466955896883052[237] = 0;
   out_4713466955896883052[238] = 0;
   out_4713466955896883052[239] = 0;
   out_4713466955896883052[240] = 0;
   out_4713466955896883052[241] = 0;
   out_4713466955896883052[242] = 0;
   out_4713466955896883052[243] = 0;
   out_4713466955896883052[244] = 0;
   out_4713466955896883052[245] = 0;
   out_4713466955896883052[246] = 0;
   out_4713466955896883052[247] = 1;
   out_4713466955896883052[248] = 0;
   out_4713466955896883052[249] = 0;
   out_4713466955896883052[250] = 0;
   out_4713466955896883052[251] = 0;
   out_4713466955896883052[252] = 0;
   out_4713466955896883052[253] = 0;
   out_4713466955896883052[254] = 0;
   out_4713466955896883052[255] = 0;
   out_4713466955896883052[256] = 0;
   out_4713466955896883052[257] = 0;
   out_4713466955896883052[258] = 0;
   out_4713466955896883052[259] = 0;
   out_4713466955896883052[260] = 0;
   out_4713466955896883052[261] = 0;
   out_4713466955896883052[262] = 0;
   out_4713466955896883052[263] = 0;
   out_4713466955896883052[264] = 0;
   out_4713466955896883052[265] = 0;
   out_4713466955896883052[266] = 1;
   out_4713466955896883052[267] = 0;
   out_4713466955896883052[268] = 0;
   out_4713466955896883052[269] = 0;
   out_4713466955896883052[270] = 0;
   out_4713466955896883052[271] = 0;
   out_4713466955896883052[272] = 0;
   out_4713466955896883052[273] = 0;
   out_4713466955896883052[274] = 0;
   out_4713466955896883052[275] = 0;
   out_4713466955896883052[276] = 0;
   out_4713466955896883052[277] = 0;
   out_4713466955896883052[278] = 0;
   out_4713466955896883052[279] = 0;
   out_4713466955896883052[280] = 0;
   out_4713466955896883052[281] = 0;
   out_4713466955896883052[282] = 0;
   out_4713466955896883052[283] = 0;
   out_4713466955896883052[284] = 0;
   out_4713466955896883052[285] = 1;
   out_4713466955896883052[286] = 0;
   out_4713466955896883052[287] = 0;
   out_4713466955896883052[288] = 0;
   out_4713466955896883052[289] = 0;
   out_4713466955896883052[290] = 0;
   out_4713466955896883052[291] = 0;
   out_4713466955896883052[292] = 0;
   out_4713466955896883052[293] = 0;
   out_4713466955896883052[294] = 0;
   out_4713466955896883052[295] = 0;
   out_4713466955896883052[296] = 0;
   out_4713466955896883052[297] = 0;
   out_4713466955896883052[298] = 0;
   out_4713466955896883052[299] = 0;
   out_4713466955896883052[300] = 0;
   out_4713466955896883052[301] = 0;
   out_4713466955896883052[302] = 0;
   out_4713466955896883052[303] = 0;
   out_4713466955896883052[304] = 1;
   out_4713466955896883052[305] = 0;
   out_4713466955896883052[306] = 0;
   out_4713466955896883052[307] = 0;
   out_4713466955896883052[308] = 0;
   out_4713466955896883052[309] = 0;
   out_4713466955896883052[310] = 0;
   out_4713466955896883052[311] = 0;
   out_4713466955896883052[312] = 0;
   out_4713466955896883052[313] = 0;
   out_4713466955896883052[314] = 0;
   out_4713466955896883052[315] = 0;
   out_4713466955896883052[316] = 0;
   out_4713466955896883052[317] = 0;
   out_4713466955896883052[318] = 0;
   out_4713466955896883052[319] = 0;
   out_4713466955896883052[320] = 0;
   out_4713466955896883052[321] = 0;
   out_4713466955896883052[322] = 0;
   out_4713466955896883052[323] = 1;
}
void h_4(double *state, double *unused, double *out_5319678547410710692) {
   out_5319678547410710692[0] = state[6] + state[9];
   out_5319678547410710692[1] = state[7] + state[10];
   out_5319678547410710692[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_3313842777767953019) {
   out_3313842777767953019[0] = 0;
   out_3313842777767953019[1] = 0;
   out_3313842777767953019[2] = 0;
   out_3313842777767953019[3] = 0;
   out_3313842777767953019[4] = 0;
   out_3313842777767953019[5] = 0;
   out_3313842777767953019[6] = 1;
   out_3313842777767953019[7] = 0;
   out_3313842777767953019[8] = 0;
   out_3313842777767953019[9] = 1;
   out_3313842777767953019[10] = 0;
   out_3313842777767953019[11] = 0;
   out_3313842777767953019[12] = 0;
   out_3313842777767953019[13] = 0;
   out_3313842777767953019[14] = 0;
   out_3313842777767953019[15] = 0;
   out_3313842777767953019[16] = 0;
   out_3313842777767953019[17] = 0;
   out_3313842777767953019[18] = 0;
   out_3313842777767953019[19] = 0;
   out_3313842777767953019[20] = 0;
   out_3313842777767953019[21] = 0;
   out_3313842777767953019[22] = 0;
   out_3313842777767953019[23] = 0;
   out_3313842777767953019[24] = 0;
   out_3313842777767953019[25] = 1;
   out_3313842777767953019[26] = 0;
   out_3313842777767953019[27] = 0;
   out_3313842777767953019[28] = 1;
   out_3313842777767953019[29] = 0;
   out_3313842777767953019[30] = 0;
   out_3313842777767953019[31] = 0;
   out_3313842777767953019[32] = 0;
   out_3313842777767953019[33] = 0;
   out_3313842777767953019[34] = 0;
   out_3313842777767953019[35] = 0;
   out_3313842777767953019[36] = 0;
   out_3313842777767953019[37] = 0;
   out_3313842777767953019[38] = 0;
   out_3313842777767953019[39] = 0;
   out_3313842777767953019[40] = 0;
   out_3313842777767953019[41] = 0;
   out_3313842777767953019[42] = 0;
   out_3313842777767953019[43] = 0;
   out_3313842777767953019[44] = 1;
   out_3313842777767953019[45] = 0;
   out_3313842777767953019[46] = 0;
   out_3313842777767953019[47] = 1;
   out_3313842777767953019[48] = 0;
   out_3313842777767953019[49] = 0;
   out_3313842777767953019[50] = 0;
   out_3313842777767953019[51] = 0;
   out_3313842777767953019[52] = 0;
   out_3313842777767953019[53] = 0;
}
void h_10(double *state, double *unused, double *out_4490998968706360584) {
   out_4490998968706360584[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_4490998968706360584[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_4490998968706360584[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_7837264002874199929) {
   out_7837264002874199929[0] = 0;
   out_7837264002874199929[1] = 9.8100000000000005*cos(state[1]);
   out_7837264002874199929[2] = 0;
   out_7837264002874199929[3] = 0;
   out_7837264002874199929[4] = -state[8];
   out_7837264002874199929[5] = state[7];
   out_7837264002874199929[6] = 0;
   out_7837264002874199929[7] = state[5];
   out_7837264002874199929[8] = -state[4];
   out_7837264002874199929[9] = 0;
   out_7837264002874199929[10] = 0;
   out_7837264002874199929[11] = 0;
   out_7837264002874199929[12] = 1;
   out_7837264002874199929[13] = 0;
   out_7837264002874199929[14] = 0;
   out_7837264002874199929[15] = 1;
   out_7837264002874199929[16] = 0;
   out_7837264002874199929[17] = 0;
   out_7837264002874199929[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_7837264002874199929[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_7837264002874199929[20] = 0;
   out_7837264002874199929[21] = state[8];
   out_7837264002874199929[22] = 0;
   out_7837264002874199929[23] = -state[6];
   out_7837264002874199929[24] = -state[5];
   out_7837264002874199929[25] = 0;
   out_7837264002874199929[26] = state[3];
   out_7837264002874199929[27] = 0;
   out_7837264002874199929[28] = 0;
   out_7837264002874199929[29] = 0;
   out_7837264002874199929[30] = 0;
   out_7837264002874199929[31] = 1;
   out_7837264002874199929[32] = 0;
   out_7837264002874199929[33] = 0;
   out_7837264002874199929[34] = 1;
   out_7837264002874199929[35] = 0;
   out_7837264002874199929[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_7837264002874199929[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_7837264002874199929[38] = 0;
   out_7837264002874199929[39] = -state[7];
   out_7837264002874199929[40] = state[6];
   out_7837264002874199929[41] = 0;
   out_7837264002874199929[42] = state[4];
   out_7837264002874199929[43] = -state[3];
   out_7837264002874199929[44] = 0;
   out_7837264002874199929[45] = 0;
   out_7837264002874199929[46] = 0;
   out_7837264002874199929[47] = 0;
   out_7837264002874199929[48] = 0;
   out_7837264002874199929[49] = 0;
   out_7837264002874199929[50] = 1;
   out_7837264002874199929[51] = 0;
   out_7837264002874199929[52] = 0;
   out_7837264002874199929[53] = 1;
}
void h_13(double *state, double *unused, double *out_1415195624153798768) {
   out_1415195624153798768[0] = state[3];
   out_1415195624153798768[1] = state[4];
   out_1415195624153798768[2] = state[5];
}
void H_13(double *state, double *unused, double *out_101568952435620218) {
   out_101568952435620218[0] = 0;
   out_101568952435620218[1] = 0;
   out_101568952435620218[2] = 0;
   out_101568952435620218[3] = 1;
   out_101568952435620218[4] = 0;
   out_101568952435620218[5] = 0;
   out_101568952435620218[6] = 0;
   out_101568952435620218[7] = 0;
   out_101568952435620218[8] = 0;
   out_101568952435620218[9] = 0;
   out_101568952435620218[10] = 0;
   out_101568952435620218[11] = 0;
   out_101568952435620218[12] = 0;
   out_101568952435620218[13] = 0;
   out_101568952435620218[14] = 0;
   out_101568952435620218[15] = 0;
   out_101568952435620218[16] = 0;
   out_101568952435620218[17] = 0;
   out_101568952435620218[18] = 0;
   out_101568952435620218[19] = 0;
   out_101568952435620218[20] = 0;
   out_101568952435620218[21] = 0;
   out_101568952435620218[22] = 1;
   out_101568952435620218[23] = 0;
   out_101568952435620218[24] = 0;
   out_101568952435620218[25] = 0;
   out_101568952435620218[26] = 0;
   out_101568952435620218[27] = 0;
   out_101568952435620218[28] = 0;
   out_101568952435620218[29] = 0;
   out_101568952435620218[30] = 0;
   out_101568952435620218[31] = 0;
   out_101568952435620218[32] = 0;
   out_101568952435620218[33] = 0;
   out_101568952435620218[34] = 0;
   out_101568952435620218[35] = 0;
   out_101568952435620218[36] = 0;
   out_101568952435620218[37] = 0;
   out_101568952435620218[38] = 0;
   out_101568952435620218[39] = 0;
   out_101568952435620218[40] = 0;
   out_101568952435620218[41] = 1;
   out_101568952435620218[42] = 0;
   out_101568952435620218[43] = 0;
   out_101568952435620218[44] = 0;
   out_101568952435620218[45] = 0;
   out_101568952435620218[46] = 0;
   out_101568952435620218[47] = 0;
   out_101568952435620218[48] = 0;
   out_101568952435620218[49] = 0;
   out_101568952435620218[50] = 0;
   out_101568952435620218[51] = 0;
   out_101568952435620218[52] = 0;
   out_101568952435620218[53] = 0;
}
void h_14(double *state, double *unused, double *out_8867551271033145090) {
   out_8867551271033145090[0] = state[6];
   out_8867551271033145090[1] = state[7];
   out_8867551271033145090[2] = state[8];
}
void H_14(double *state, double *unused, double *out_649398078571531510) {
   out_649398078571531510[0] = 0;
   out_649398078571531510[1] = 0;
   out_649398078571531510[2] = 0;
   out_649398078571531510[3] = 0;
   out_649398078571531510[4] = 0;
   out_649398078571531510[5] = 0;
   out_649398078571531510[6] = 1;
   out_649398078571531510[7] = 0;
   out_649398078571531510[8] = 0;
   out_649398078571531510[9] = 0;
   out_649398078571531510[10] = 0;
   out_649398078571531510[11] = 0;
   out_649398078571531510[12] = 0;
   out_649398078571531510[13] = 0;
   out_649398078571531510[14] = 0;
   out_649398078571531510[15] = 0;
   out_649398078571531510[16] = 0;
   out_649398078571531510[17] = 0;
   out_649398078571531510[18] = 0;
   out_649398078571531510[19] = 0;
   out_649398078571531510[20] = 0;
   out_649398078571531510[21] = 0;
   out_649398078571531510[22] = 0;
   out_649398078571531510[23] = 0;
   out_649398078571531510[24] = 0;
   out_649398078571531510[25] = 1;
   out_649398078571531510[26] = 0;
   out_649398078571531510[27] = 0;
   out_649398078571531510[28] = 0;
   out_649398078571531510[29] = 0;
   out_649398078571531510[30] = 0;
   out_649398078571531510[31] = 0;
   out_649398078571531510[32] = 0;
   out_649398078571531510[33] = 0;
   out_649398078571531510[34] = 0;
   out_649398078571531510[35] = 0;
   out_649398078571531510[36] = 0;
   out_649398078571531510[37] = 0;
   out_649398078571531510[38] = 0;
   out_649398078571531510[39] = 0;
   out_649398078571531510[40] = 0;
   out_649398078571531510[41] = 0;
   out_649398078571531510[42] = 0;
   out_649398078571531510[43] = 0;
   out_649398078571531510[44] = 1;
   out_649398078571531510[45] = 0;
   out_649398078571531510[46] = 0;
   out_649398078571531510[47] = 0;
   out_649398078571531510[48] = 0;
   out_649398078571531510[49] = 0;
   out_649398078571531510[50] = 0;
   out_649398078571531510[51] = 0;
   out_649398078571531510[52] = 0;
   out_649398078571531510[53] = 0;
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

void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_4, H_4, NULL, in_z, in_R, in_ea, MAHA_THRESH_4);
}
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_10, H_10, NULL, in_z, in_R, in_ea, MAHA_THRESH_10);
}
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_13, H_13, NULL, in_z, in_R, in_ea, MAHA_THRESH_13);
}
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_14, H_14, NULL, in_z, in_R, in_ea, MAHA_THRESH_14);
}
void pose_err_fun(double *nom_x, double *delta_x, double *out_325550893783355094) {
  err_fun(nom_x, delta_x, out_325550893783355094);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8957447558200098201) {
  inv_err_fun(nom_x, true_x, out_8957447558200098201);
}
void pose_H_mod_fun(double *state, double *out_4068003779822665626) {
  H_mod_fun(state, out_4068003779822665626);
}
void pose_f_fun(double *state, double dt, double *out_3064041070379260471) {
  f_fun(state,  dt, out_3064041070379260471);
}
void pose_F_fun(double *state, double dt, double *out_4713466955896883052) {
  F_fun(state,  dt, out_4713466955896883052);
}
void pose_h_4(double *state, double *unused, double *out_5319678547410710692) {
  h_4(state, unused, out_5319678547410710692);
}
void pose_H_4(double *state, double *unused, double *out_3313842777767953019) {
  H_4(state, unused, out_3313842777767953019);
}
void pose_h_10(double *state, double *unused, double *out_4490998968706360584) {
  h_10(state, unused, out_4490998968706360584);
}
void pose_H_10(double *state, double *unused, double *out_7837264002874199929) {
  H_10(state, unused, out_7837264002874199929);
}
void pose_h_13(double *state, double *unused, double *out_1415195624153798768) {
  h_13(state, unused, out_1415195624153798768);
}
void pose_H_13(double *state, double *unused, double *out_101568952435620218) {
  H_13(state, unused, out_101568952435620218);
}
void pose_h_14(double *state, double *unused, double *out_8867551271033145090) {
  h_14(state, unused, out_8867551271033145090);
}
void pose_H_14(double *state, double *unused, double *out_649398078571531510) {
  H_14(state, unused, out_649398078571531510);
}
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
}

const EKF pose = {
  .name = "pose",
  .kinds = { 4, 10, 13, 14 },
  .feature_kinds = {  },
  .f_fun = pose_f_fun,
  .F_fun = pose_F_fun,
  .err_fun = pose_err_fun,
  .inv_err_fun = pose_inv_err_fun,
  .H_mod_fun = pose_H_mod_fun,
  .predict = pose_predict,
  .hs = {
    { 4, pose_h_4 },
    { 10, pose_h_10 },
    { 13, pose_h_13 },
    { 14, pose_h_14 },
  },
  .Hs = {
    { 4, pose_H_4 },
    { 10, pose_H_10 },
    { 13, pose_H_13 },
    { 14, pose_H_14 },
  },
  .updates = {
    { 4, pose_update_4 },
    { 10, pose_update_10 },
    { 13, pose_update_13 },
    { 14, pose_update_14 },
  },
  .Hes = {
  },
  .sets = {
  },
  .extra_routines = {
  },
};

ekf_lib_init(pose)
