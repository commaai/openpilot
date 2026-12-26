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
void err_fun(double *nom_x, double *delta_x, double *out_6943669684353992040) {
   out_6943669684353992040[0] = delta_x[0] + nom_x[0];
   out_6943669684353992040[1] = delta_x[1] + nom_x[1];
   out_6943669684353992040[2] = delta_x[2] + nom_x[2];
   out_6943669684353992040[3] = delta_x[3] + nom_x[3];
   out_6943669684353992040[4] = delta_x[4] + nom_x[4];
   out_6943669684353992040[5] = delta_x[5] + nom_x[5];
   out_6943669684353992040[6] = delta_x[6] + nom_x[6];
   out_6943669684353992040[7] = delta_x[7] + nom_x[7];
   out_6943669684353992040[8] = delta_x[8] + nom_x[8];
   out_6943669684353992040[9] = delta_x[9] + nom_x[9];
   out_6943669684353992040[10] = delta_x[10] + nom_x[10];
   out_6943669684353992040[11] = delta_x[11] + nom_x[11];
   out_6943669684353992040[12] = delta_x[12] + nom_x[12];
   out_6943669684353992040[13] = delta_x[13] + nom_x[13];
   out_6943669684353992040[14] = delta_x[14] + nom_x[14];
   out_6943669684353992040[15] = delta_x[15] + nom_x[15];
   out_6943669684353992040[16] = delta_x[16] + nom_x[16];
   out_6943669684353992040[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1323727608764158313) {
   out_1323727608764158313[0] = -nom_x[0] + true_x[0];
   out_1323727608764158313[1] = -nom_x[1] + true_x[1];
   out_1323727608764158313[2] = -nom_x[2] + true_x[2];
   out_1323727608764158313[3] = -nom_x[3] + true_x[3];
   out_1323727608764158313[4] = -nom_x[4] + true_x[4];
   out_1323727608764158313[5] = -nom_x[5] + true_x[5];
   out_1323727608764158313[6] = -nom_x[6] + true_x[6];
   out_1323727608764158313[7] = -nom_x[7] + true_x[7];
   out_1323727608764158313[8] = -nom_x[8] + true_x[8];
   out_1323727608764158313[9] = -nom_x[9] + true_x[9];
   out_1323727608764158313[10] = -nom_x[10] + true_x[10];
   out_1323727608764158313[11] = -nom_x[11] + true_x[11];
   out_1323727608764158313[12] = -nom_x[12] + true_x[12];
   out_1323727608764158313[13] = -nom_x[13] + true_x[13];
   out_1323727608764158313[14] = -nom_x[14] + true_x[14];
   out_1323727608764158313[15] = -nom_x[15] + true_x[15];
   out_1323727608764158313[16] = -nom_x[16] + true_x[16];
   out_1323727608764158313[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_1383647158266991692) {
   out_1383647158266991692[0] = 1.0;
   out_1383647158266991692[1] = 0.0;
   out_1383647158266991692[2] = 0.0;
   out_1383647158266991692[3] = 0.0;
   out_1383647158266991692[4] = 0.0;
   out_1383647158266991692[5] = 0.0;
   out_1383647158266991692[6] = 0.0;
   out_1383647158266991692[7] = 0.0;
   out_1383647158266991692[8] = 0.0;
   out_1383647158266991692[9] = 0.0;
   out_1383647158266991692[10] = 0.0;
   out_1383647158266991692[11] = 0.0;
   out_1383647158266991692[12] = 0.0;
   out_1383647158266991692[13] = 0.0;
   out_1383647158266991692[14] = 0.0;
   out_1383647158266991692[15] = 0.0;
   out_1383647158266991692[16] = 0.0;
   out_1383647158266991692[17] = 0.0;
   out_1383647158266991692[18] = 0.0;
   out_1383647158266991692[19] = 1.0;
   out_1383647158266991692[20] = 0.0;
   out_1383647158266991692[21] = 0.0;
   out_1383647158266991692[22] = 0.0;
   out_1383647158266991692[23] = 0.0;
   out_1383647158266991692[24] = 0.0;
   out_1383647158266991692[25] = 0.0;
   out_1383647158266991692[26] = 0.0;
   out_1383647158266991692[27] = 0.0;
   out_1383647158266991692[28] = 0.0;
   out_1383647158266991692[29] = 0.0;
   out_1383647158266991692[30] = 0.0;
   out_1383647158266991692[31] = 0.0;
   out_1383647158266991692[32] = 0.0;
   out_1383647158266991692[33] = 0.0;
   out_1383647158266991692[34] = 0.0;
   out_1383647158266991692[35] = 0.0;
   out_1383647158266991692[36] = 0.0;
   out_1383647158266991692[37] = 0.0;
   out_1383647158266991692[38] = 1.0;
   out_1383647158266991692[39] = 0.0;
   out_1383647158266991692[40] = 0.0;
   out_1383647158266991692[41] = 0.0;
   out_1383647158266991692[42] = 0.0;
   out_1383647158266991692[43] = 0.0;
   out_1383647158266991692[44] = 0.0;
   out_1383647158266991692[45] = 0.0;
   out_1383647158266991692[46] = 0.0;
   out_1383647158266991692[47] = 0.0;
   out_1383647158266991692[48] = 0.0;
   out_1383647158266991692[49] = 0.0;
   out_1383647158266991692[50] = 0.0;
   out_1383647158266991692[51] = 0.0;
   out_1383647158266991692[52] = 0.0;
   out_1383647158266991692[53] = 0.0;
   out_1383647158266991692[54] = 0.0;
   out_1383647158266991692[55] = 0.0;
   out_1383647158266991692[56] = 0.0;
   out_1383647158266991692[57] = 1.0;
   out_1383647158266991692[58] = 0.0;
   out_1383647158266991692[59] = 0.0;
   out_1383647158266991692[60] = 0.0;
   out_1383647158266991692[61] = 0.0;
   out_1383647158266991692[62] = 0.0;
   out_1383647158266991692[63] = 0.0;
   out_1383647158266991692[64] = 0.0;
   out_1383647158266991692[65] = 0.0;
   out_1383647158266991692[66] = 0.0;
   out_1383647158266991692[67] = 0.0;
   out_1383647158266991692[68] = 0.0;
   out_1383647158266991692[69] = 0.0;
   out_1383647158266991692[70] = 0.0;
   out_1383647158266991692[71] = 0.0;
   out_1383647158266991692[72] = 0.0;
   out_1383647158266991692[73] = 0.0;
   out_1383647158266991692[74] = 0.0;
   out_1383647158266991692[75] = 0.0;
   out_1383647158266991692[76] = 1.0;
   out_1383647158266991692[77] = 0.0;
   out_1383647158266991692[78] = 0.0;
   out_1383647158266991692[79] = 0.0;
   out_1383647158266991692[80] = 0.0;
   out_1383647158266991692[81] = 0.0;
   out_1383647158266991692[82] = 0.0;
   out_1383647158266991692[83] = 0.0;
   out_1383647158266991692[84] = 0.0;
   out_1383647158266991692[85] = 0.0;
   out_1383647158266991692[86] = 0.0;
   out_1383647158266991692[87] = 0.0;
   out_1383647158266991692[88] = 0.0;
   out_1383647158266991692[89] = 0.0;
   out_1383647158266991692[90] = 0.0;
   out_1383647158266991692[91] = 0.0;
   out_1383647158266991692[92] = 0.0;
   out_1383647158266991692[93] = 0.0;
   out_1383647158266991692[94] = 0.0;
   out_1383647158266991692[95] = 1.0;
   out_1383647158266991692[96] = 0.0;
   out_1383647158266991692[97] = 0.0;
   out_1383647158266991692[98] = 0.0;
   out_1383647158266991692[99] = 0.0;
   out_1383647158266991692[100] = 0.0;
   out_1383647158266991692[101] = 0.0;
   out_1383647158266991692[102] = 0.0;
   out_1383647158266991692[103] = 0.0;
   out_1383647158266991692[104] = 0.0;
   out_1383647158266991692[105] = 0.0;
   out_1383647158266991692[106] = 0.0;
   out_1383647158266991692[107] = 0.0;
   out_1383647158266991692[108] = 0.0;
   out_1383647158266991692[109] = 0.0;
   out_1383647158266991692[110] = 0.0;
   out_1383647158266991692[111] = 0.0;
   out_1383647158266991692[112] = 0.0;
   out_1383647158266991692[113] = 0.0;
   out_1383647158266991692[114] = 1.0;
   out_1383647158266991692[115] = 0.0;
   out_1383647158266991692[116] = 0.0;
   out_1383647158266991692[117] = 0.0;
   out_1383647158266991692[118] = 0.0;
   out_1383647158266991692[119] = 0.0;
   out_1383647158266991692[120] = 0.0;
   out_1383647158266991692[121] = 0.0;
   out_1383647158266991692[122] = 0.0;
   out_1383647158266991692[123] = 0.0;
   out_1383647158266991692[124] = 0.0;
   out_1383647158266991692[125] = 0.0;
   out_1383647158266991692[126] = 0.0;
   out_1383647158266991692[127] = 0.0;
   out_1383647158266991692[128] = 0.0;
   out_1383647158266991692[129] = 0.0;
   out_1383647158266991692[130] = 0.0;
   out_1383647158266991692[131] = 0.0;
   out_1383647158266991692[132] = 0.0;
   out_1383647158266991692[133] = 1.0;
   out_1383647158266991692[134] = 0.0;
   out_1383647158266991692[135] = 0.0;
   out_1383647158266991692[136] = 0.0;
   out_1383647158266991692[137] = 0.0;
   out_1383647158266991692[138] = 0.0;
   out_1383647158266991692[139] = 0.0;
   out_1383647158266991692[140] = 0.0;
   out_1383647158266991692[141] = 0.0;
   out_1383647158266991692[142] = 0.0;
   out_1383647158266991692[143] = 0.0;
   out_1383647158266991692[144] = 0.0;
   out_1383647158266991692[145] = 0.0;
   out_1383647158266991692[146] = 0.0;
   out_1383647158266991692[147] = 0.0;
   out_1383647158266991692[148] = 0.0;
   out_1383647158266991692[149] = 0.0;
   out_1383647158266991692[150] = 0.0;
   out_1383647158266991692[151] = 0.0;
   out_1383647158266991692[152] = 1.0;
   out_1383647158266991692[153] = 0.0;
   out_1383647158266991692[154] = 0.0;
   out_1383647158266991692[155] = 0.0;
   out_1383647158266991692[156] = 0.0;
   out_1383647158266991692[157] = 0.0;
   out_1383647158266991692[158] = 0.0;
   out_1383647158266991692[159] = 0.0;
   out_1383647158266991692[160] = 0.0;
   out_1383647158266991692[161] = 0.0;
   out_1383647158266991692[162] = 0.0;
   out_1383647158266991692[163] = 0.0;
   out_1383647158266991692[164] = 0.0;
   out_1383647158266991692[165] = 0.0;
   out_1383647158266991692[166] = 0.0;
   out_1383647158266991692[167] = 0.0;
   out_1383647158266991692[168] = 0.0;
   out_1383647158266991692[169] = 0.0;
   out_1383647158266991692[170] = 0.0;
   out_1383647158266991692[171] = 1.0;
   out_1383647158266991692[172] = 0.0;
   out_1383647158266991692[173] = 0.0;
   out_1383647158266991692[174] = 0.0;
   out_1383647158266991692[175] = 0.0;
   out_1383647158266991692[176] = 0.0;
   out_1383647158266991692[177] = 0.0;
   out_1383647158266991692[178] = 0.0;
   out_1383647158266991692[179] = 0.0;
   out_1383647158266991692[180] = 0.0;
   out_1383647158266991692[181] = 0.0;
   out_1383647158266991692[182] = 0.0;
   out_1383647158266991692[183] = 0.0;
   out_1383647158266991692[184] = 0.0;
   out_1383647158266991692[185] = 0.0;
   out_1383647158266991692[186] = 0.0;
   out_1383647158266991692[187] = 0.0;
   out_1383647158266991692[188] = 0.0;
   out_1383647158266991692[189] = 0.0;
   out_1383647158266991692[190] = 1.0;
   out_1383647158266991692[191] = 0.0;
   out_1383647158266991692[192] = 0.0;
   out_1383647158266991692[193] = 0.0;
   out_1383647158266991692[194] = 0.0;
   out_1383647158266991692[195] = 0.0;
   out_1383647158266991692[196] = 0.0;
   out_1383647158266991692[197] = 0.0;
   out_1383647158266991692[198] = 0.0;
   out_1383647158266991692[199] = 0.0;
   out_1383647158266991692[200] = 0.0;
   out_1383647158266991692[201] = 0.0;
   out_1383647158266991692[202] = 0.0;
   out_1383647158266991692[203] = 0.0;
   out_1383647158266991692[204] = 0.0;
   out_1383647158266991692[205] = 0.0;
   out_1383647158266991692[206] = 0.0;
   out_1383647158266991692[207] = 0.0;
   out_1383647158266991692[208] = 0.0;
   out_1383647158266991692[209] = 1.0;
   out_1383647158266991692[210] = 0.0;
   out_1383647158266991692[211] = 0.0;
   out_1383647158266991692[212] = 0.0;
   out_1383647158266991692[213] = 0.0;
   out_1383647158266991692[214] = 0.0;
   out_1383647158266991692[215] = 0.0;
   out_1383647158266991692[216] = 0.0;
   out_1383647158266991692[217] = 0.0;
   out_1383647158266991692[218] = 0.0;
   out_1383647158266991692[219] = 0.0;
   out_1383647158266991692[220] = 0.0;
   out_1383647158266991692[221] = 0.0;
   out_1383647158266991692[222] = 0.0;
   out_1383647158266991692[223] = 0.0;
   out_1383647158266991692[224] = 0.0;
   out_1383647158266991692[225] = 0.0;
   out_1383647158266991692[226] = 0.0;
   out_1383647158266991692[227] = 0.0;
   out_1383647158266991692[228] = 1.0;
   out_1383647158266991692[229] = 0.0;
   out_1383647158266991692[230] = 0.0;
   out_1383647158266991692[231] = 0.0;
   out_1383647158266991692[232] = 0.0;
   out_1383647158266991692[233] = 0.0;
   out_1383647158266991692[234] = 0.0;
   out_1383647158266991692[235] = 0.0;
   out_1383647158266991692[236] = 0.0;
   out_1383647158266991692[237] = 0.0;
   out_1383647158266991692[238] = 0.0;
   out_1383647158266991692[239] = 0.0;
   out_1383647158266991692[240] = 0.0;
   out_1383647158266991692[241] = 0.0;
   out_1383647158266991692[242] = 0.0;
   out_1383647158266991692[243] = 0.0;
   out_1383647158266991692[244] = 0.0;
   out_1383647158266991692[245] = 0.0;
   out_1383647158266991692[246] = 0.0;
   out_1383647158266991692[247] = 1.0;
   out_1383647158266991692[248] = 0.0;
   out_1383647158266991692[249] = 0.0;
   out_1383647158266991692[250] = 0.0;
   out_1383647158266991692[251] = 0.0;
   out_1383647158266991692[252] = 0.0;
   out_1383647158266991692[253] = 0.0;
   out_1383647158266991692[254] = 0.0;
   out_1383647158266991692[255] = 0.0;
   out_1383647158266991692[256] = 0.0;
   out_1383647158266991692[257] = 0.0;
   out_1383647158266991692[258] = 0.0;
   out_1383647158266991692[259] = 0.0;
   out_1383647158266991692[260] = 0.0;
   out_1383647158266991692[261] = 0.0;
   out_1383647158266991692[262] = 0.0;
   out_1383647158266991692[263] = 0.0;
   out_1383647158266991692[264] = 0.0;
   out_1383647158266991692[265] = 0.0;
   out_1383647158266991692[266] = 1.0;
   out_1383647158266991692[267] = 0.0;
   out_1383647158266991692[268] = 0.0;
   out_1383647158266991692[269] = 0.0;
   out_1383647158266991692[270] = 0.0;
   out_1383647158266991692[271] = 0.0;
   out_1383647158266991692[272] = 0.0;
   out_1383647158266991692[273] = 0.0;
   out_1383647158266991692[274] = 0.0;
   out_1383647158266991692[275] = 0.0;
   out_1383647158266991692[276] = 0.0;
   out_1383647158266991692[277] = 0.0;
   out_1383647158266991692[278] = 0.0;
   out_1383647158266991692[279] = 0.0;
   out_1383647158266991692[280] = 0.0;
   out_1383647158266991692[281] = 0.0;
   out_1383647158266991692[282] = 0.0;
   out_1383647158266991692[283] = 0.0;
   out_1383647158266991692[284] = 0.0;
   out_1383647158266991692[285] = 1.0;
   out_1383647158266991692[286] = 0.0;
   out_1383647158266991692[287] = 0.0;
   out_1383647158266991692[288] = 0.0;
   out_1383647158266991692[289] = 0.0;
   out_1383647158266991692[290] = 0.0;
   out_1383647158266991692[291] = 0.0;
   out_1383647158266991692[292] = 0.0;
   out_1383647158266991692[293] = 0.0;
   out_1383647158266991692[294] = 0.0;
   out_1383647158266991692[295] = 0.0;
   out_1383647158266991692[296] = 0.0;
   out_1383647158266991692[297] = 0.0;
   out_1383647158266991692[298] = 0.0;
   out_1383647158266991692[299] = 0.0;
   out_1383647158266991692[300] = 0.0;
   out_1383647158266991692[301] = 0.0;
   out_1383647158266991692[302] = 0.0;
   out_1383647158266991692[303] = 0.0;
   out_1383647158266991692[304] = 1.0;
   out_1383647158266991692[305] = 0.0;
   out_1383647158266991692[306] = 0.0;
   out_1383647158266991692[307] = 0.0;
   out_1383647158266991692[308] = 0.0;
   out_1383647158266991692[309] = 0.0;
   out_1383647158266991692[310] = 0.0;
   out_1383647158266991692[311] = 0.0;
   out_1383647158266991692[312] = 0.0;
   out_1383647158266991692[313] = 0.0;
   out_1383647158266991692[314] = 0.0;
   out_1383647158266991692[315] = 0.0;
   out_1383647158266991692[316] = 0.0;
   out_1383647158266991692[317] = 0.0;
   out_1383647158266991692[318] = 0.0;
   out_1383647158266991692[319] = 0.0;
   out_1383647158266991692[320] = 0.0;
   out_1383647158266991692[321] = 0.0;
   out_1383647158266991692[322] = 0.0;
   out_1383647158266991692[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_1299352503944812947) {
   out_1299352503944812947[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_1299352503944812947[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_1299352503944812947[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_1299352503944812947[3] = dt*state[12] + state[3];
   out_1299352503944812947[4] = dt*state[13] + state[4];
   out_1299352503944812947[5] = dt*state[14] + state[5];
   out_1299352503944812947[6] = state[6];
   out_1299352503944812947[7] = state[7];
   out_1299352503944812947[8] = state[8];
   out_1299352503944812947[9] = state[9];
   out_1299352503944812947[10] = state[10];
   out_1299352503944812947[11] = state[11];
   out_1299352503944812947[12] = state[12];
   out_1299352503944812947[13] = state[13];
   out_1299352503944812947[14] = state[14];
   out_1299352503944812947[15] = state[15];
   out_1299352503944812947[16] = state[16];
   out_1299352503944812947[17] = state[17];
}
void F_fun(double *state, double dt, double *out_2766693978712768830) {
   out_2766693978712768830[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2766693978712768830[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2766693978712768830[2] = 0;
   out_2766693978712768830[3] = 0;
   out_2766693978712768830[4] = 0;
   out_2766693978712768830[5] = 0;
   out_2766693978712768830[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2766693978712768830[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2766693978712768830[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2766693978712768830[9] = 0;
   out_2766693978712768830[10] = 0;
   out_2766693978712768830[11] = 0;
   out_2766693978712768830[12] = 0;
   out_2766693978712768830[13] = 0;
   out_2766693978712768830[14] = 0;
   out_2766693978712768830[15] = 0;
   out_2766693978712768830[16] = 0;
   out_2766693978712768830[17] = 0;
   out_2766693978712768830[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2766693978712768830[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2766693978712768830[20] = 0;
   out_2766693978712768830[21] = 0;
   out_2766693978712768830[22] = 0;
   out_2766693978712768830[23] = 0;
   out_2766693978712768830[24] = 0;
   out_2766693978712768830[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2766693978712768830[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2766693978712768830[27] = 0;
   out_2766693978712768830[28] = 0;
   out_2766693978712768830[29] = 0;
   out_2766693978712768830[30] = 0;
   out_2766693978712768830[31] = 0;
   out_2766693978712768830[32] = 0;
   out_2766693978712768830[33] = 0;
   out_2766693978712768830[34] = 0;
   out_2766693978712768830[35] = 0;
   out_2766693978712768830[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2766693978712768830[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2766693978712768830[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2766693978712768830[39] = 0;
   out_2766693978712768830[40] = 0;
   out_2766693978712768830[41] = 0;
   out_2766693978712768830[42] = 0;
   out_2766693978712768830[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2766693978712768830[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2766693978712768830[45] = 0;
   out_2766693978712768830[46] = 0;
   out_2766693978712768830[47] = 0;
   out_2766693978712768830[48] = 0;
   out_2766693978712768830[49] = 0;
   out_2766693978712768830[50] = 0;
   out_2766693978712768830[51] = 0;
   out_2766693978712768830[52] = 0;
   out_2766693978712768830[53] = 0;
   out_2766693978712768830[54] = 0;
   out_2766693978712768830[55] = 0;
   out_2766693978712768830[56] = 0;
   out_2766693978712768830[57] = 1;
   out_2766693978712768830[58] = 0;
   out_2766693978712768830[59] = 0;
   out_2766693978712768830[60] = 0;
   out_2766693978712768830[61] = 0;
   out_2766693978712768830[62] = 0;
   out_2766693978712768830[63] = 0;
   out_2766693978712768830[64] = 0;
   out_2766693978712768830[65] = 0;
   out_2766693978712768830[66] = dt;
   out_2766693978712768830[67] = 0;
   out_2766693978712768830[68] = 0;
   out_2766693978712768830[69] = 0;
   out_2766693978712768830[70] = 0;
   out_2766693978712768830[71] = 0;
   out_2766693978712768830[72] = 0;
   out_2766693978712768830[73] = 0;
   out_2766693978712768830[74] = 0;
   out_2766693978712768830[75] = 0;
   out_2766693978712768830[76] = 1;
   out_2766693978712768830[77] = 0;
   out_2766693978712768830[78] = 0;
   out_2766693978712768830[79] = 0;
   out_2766693978712768830[80] = 0;
   out_2766693978712768830[81] = 0;
   out_2766693978712768830[82] = 0;
   out_2766693978712768830[83] = 0;
   out_2766693978712768830[84] = 0;
   out_2766693978712768830[85] = dt;
   out_2766693978712768830[86] = 0;
   out_2766693978712768830[87] = 0;
   out_2766693978712768830[88] = 0;
   out_2766693978712768830[89] = 0;
   out_2766693978712768830[90] = 0;
   out_2766693978712768830[91] = 0;
   out_2766693978712768830[92] = 0;
   out_2766693978712768830[93] = 0;
   out_2766693978712768830[94] = 0;
   out_2766693978712768830[95] = 1;
   out_2766693978712768830[96] = 0;
   out_2766693978712768830[97] = 0;
   out_2766693978712768830[98] = 0;
   out_2766693978712768830[99] = 0;
   out_2766693978712768830[100] = 0;
   out_2766693978712768830[101] = 0;
   out_2766693978712768830[102] = 0;
   out_2766693978712768830[103] = 0;
   out_2766693978712768830[104] = dt;
   out_2766693978712768830[105] = 0;
   out_2766693978712768830[106] = 0;
   out_2766693978712768830[107] = 0;
   out_2766693978712768830[108] = 0;
   out_2766693978712768830[109] = 0;
   out_2766693978712768830[110] = 0;
   out_2766693978712768830[111] = 0;
   out_2766693978712768830[112] = 0;
   out_2766693978712768830[113] = 0;
   out_2766693978712768830[114] = 1;
   out_2766693978712768830[115] = 0;
   out_2766693978712768830[116] = 0;
   out_2766693978712768830[117] = 0;
   out_2766693978712768830[118] = 0;
   out_2766693978712768830[119] = 0;
   out_2766693978712768830[120] = 0;
   out_2766693978712768830[121] = 0;
   out_2766693978712768830[122] = 0;
   out_2766693978712768830[123] = 0;
   out_2766693978712768830[124] = 0;
   out_2766693978712768830[125] = 0;
   out_2766693978712768830[126] = 0;
   out_2766693978712768830[127] = 0;
   out_2766693978712768830[128] = 0;
   out_2766693978712768830[129] = 0;
   out_2766693978712768830[130] = 0;
   out_2766693978712768830[131] = 0;
   out_2766693978712768830[132] = 0;
   out_2766693978712768830[133] = 1;
   out_2766693978712768830[134] = 0;
   out_2766693978712768830[135] = 0;
   out_2766693978712768830[136] = 0;
   out_2766693978712768830[137] = 0;
   out_2766693978712768830[138] = 0;
   out_2766693978712768830[139] = 0;
   out_2766693978712768830[140] = 0;
   out_2766693978712768830[141] = 0;
   out_2766693978712768830[142] = 0;
   out_2766693978712768830[143] = 0;
   out_2766693978712768830[144] = 0;
   out_2766693978712768830[145] = 0;
   out_2766693978712768830[146] = 0;
   out_2766693978712768830[147] = 0;
   out_2766693978712768830[148] = 0;
   out_2766693978712768830[149] = 0;
   out_2766693978712768830[150] = 0;
   out_2766693978712768830[151] = 0;
   out_2766693978712768830[152] = 1;
   out_2766693978712768830[153] = 0;
   out_2766693978712768830[154] = 0;
   out_2766693978712768830[155] = 0;
   out_2766693978712768830[156] = 0;
   out_2766693978712768830[157] = 0;
   out_2766693978712768830[158] = 0;
   out_2766693978712768830[159] = 0;
   out_2766693978712768830[160] = 0;
   out_2766693978712768830[161] = 0;
   out_2766693978712768830[162] = 0;
   out_2766693978712768830[163] = 0;
   out_2766693978712768830[164] = 0;
   out_2766693978712768830[165] = 0;
   out_2766693978712768830[166] = 0;
   out_2766693978712768830[167] = 0;
   out_2766693978712768830[168] = 0;
   out_2766693978712768830[169] = 0;
   out_2766693978712768830[170] = 0;
   out_2766693978712768830[171] = 1;
   out_2766693978712768830[172] = 0;
   out_2766693978712768830[173] = 0;
   out_2766693978712768830[174] = 0;
   out_2766693978712768830[175] = 0;
   out_2766693978712768830[176] = 0;
   out_2766693978712768830[177] = 0;
   out_2766693978712768830[178] = 0;
   out_2766693978712768830[179] = 0;
   out_2766693978712768830[180] = 0;
   out_2766693978712768830[181] = 0;
   out_2766693978712768830[182] = 0;
   out_2766693978712768830[183] = 0;
   out_2766693978712768830[184] = 0;
   out_2766693978712768830[185] = 0;
   out_2766693978712768830[186] = 0;
   out_2766693978712768830[187] = 0;
   out_2766693978712768830[188] = 0;
   out_2766693978712768830[189] = 0;
   out_2766693978712768830[190] = 1;
   out_2766693978712768830[191] = 0;
   out_2766693978712768830[192] = 0;
   out_2766693978712768830[193] = 0;
   out_2766693978712768830[194] = 0;
   out_2766693978712768830[195] = 0;
   out_2766693978712768830[196] = 0;
   out_2766693978712768830[197] = 0;
   out_2766693978712768830[198] = 0;
   out_2766693978712768830[199] = 0;
   out_2766693978712768830[200] = 0;
   out_2766693978712768830[201] = 0;
   out_2766693978712768830[202] = 0;
   out_2766693978712768830[203] = 0;
   out_2766693978712768830[204] = 0;
   out_2766693978712768830[205] = 0;
   out_2766693978712768830[206] = 0;
   out_2766693978712768830[207] = 0;
   out_2766693978712768830[208] = 0;
   out_2766693978712768830[209] = 1;
   out_2766693978712768830[210] = 0;
   out_2766693978712768830[211] = 0;
   out_2766693978712768830[212] = 0;
   out_2766693978712768830[213] = 0;
   out_2766693978712768830[214] = 0;
   out_2766693978712768830[215] = 0;
   out_2766693978712768830[216] = 0;
   out_2766693978712768830[217] = 0;
   out_2766693978712768830[218] = 0;
   out_2766693978712768830[219] = 0;
   out_2766693978712768830[220] = 0;
   out_2766693978712768830[221] = 0;
   out_2766693978712768830[222] = 0;
   out_2766693978712768830[223] = 0;
   out_2766693978712768830[224] = 0;
   out_2766693978712768830[225] = 0;
   out_2766693978712768830[226] = 0;
   out_2766693978712768830[227] = 0;
   out_2766693978712768830[228] = 1;
   out_2766693978712768830[229] = 0;
   out_2766693978712768830[230] = 0;
   out_2766693978712768830[231] = 0;
   out_2766693978712768830[232] = 0;
   out_2766693978712768830[233] = 0;
   out_2766693978712768830[234] = 0;
   out_2766693978712768830[235] = 0;
   out_2766693978712768830[236] = 0;
   out_2766693978712768830[237] = 0;
   out_2766693978712768830[238] = 0;
   out_2766693978712768830[239] = 0;
   out_2766693978712768830[240] = 0;
   out_2766693978712768830[241] = 0;
   out_2766693978712768830[242] = 0;
   out_2766693978712768830[243] = 0;
   out_2766693978712768830[244] = 0;
   out_2766693978712768830[245] = 0;
   out_2766693978712768830[246] = 0;
   out_2766693978712768830[247] = 1;
   out_2766693978712768830[248] = 0;
   out_2766693978712768830[249] = 0;
   out_2766693978712768830[250] = 0;
   out_2766693978712768830[251] = 0;
   out_2766693978712768830[252] = 0;
   out_2766693978712768830[253] = 0;
   out_2766693978712768830[254] = 0;
   out_2766693978712768830[255] = 0;
   out_2766693978712768830[256] = 0;
   out_2766693978712768830[257] = 0;
   out_2766693978712768830[258] = 0;
   out_2766693978712768830[259] = 0;
   out_2766693978712768830[260] = 0;
   out_2766693978712768830[261] = 0;
   out_2766693978712768830[262] = 0;
   out_2766693978712768830[263] = 0;
   out_2766693978712768830[264] = 0;
   out_2766693978712768830[265] = 0;
   out_2766693978712768830[266] = 1;
   out_2766693978712768830[267] = 0;
   out_2766693978712768830[268] = 0;
   out_2766693978712768830[269] = 0;
   out_2766693978712768830[270] = 0;
   out_2766693978712768830[271] = 0;
   out_2766693978712768830[272] = 0;
   out_2766693978712768830[273] = 0;
   out_2766693978712768830[274] = 0;
   out_2766693978712768830[275] = 0;
   out_2766693978712768830[276] = 0;
   out_2766693978712768830[277] = 0;
   out_2766693978712768830[278] = 0;
   out_2766693978712768830[279] = 0;
   out_2766693978712768830[280] = 0;
   out_2766693978712768830[281] = 0;
   out_2766693978712768830[282] = 0;
   out_2766693978712768830[283] = 0;
   out_2766693978712768830[284] = 0;
   out_2766693978712768830[285] = 1;
   out_2766693978712768830[286] = 0;
   out_2766693978712768830[287] = 0;
   out_2766693978712768830[288] = 0;
   out_2766693978712768830[289] = 0;
   out_2766693978712768830[290] = 0;
   out_2766693978712768830[291] = 0;
   out_2766693978712768830[292] = 0;
   out_2766693978712768830[293] = 0;
   out_2766693978712768830[294] = 0;
   out_2766693978712768830[295] = 0;
   out_2766693978712768830[296] = 0;
   out_2766693978712768830[297] = 0;
   out_2766693978712768830[298] = 0;
   out_2766693978712768830[299] = 0;
   out_2766693978712768830[300] = 0;
   out_2766693978712768830[301] = 0;
   out_2766693978712768830[302] = 0;
   out_2766693978712768830[303] = 0;
   out_2766693978712768830[304] = 1;
   out_2766693978712768830[305] = 0;
   out_2766693978712768830[306] = 0;
   out_2766693978712768830[307] = 0;
   out_2766693978712768830[308] = 0;
   out_2766693978712768830[309] = 0;
   out_2766693978712768830[310] = 0;
   out_2766693978712768830[311] = 0;
   out_2766693978712768830[312] = 0;
   out_2766693978712768830[313] = 0;
   out_2766693978712768830[314] = 0;
   out_2766693978712768830[315] = 0;
   out_2766693978712768830[316] = 0;
   out_2766693978712768830[317] = 0;
   out_2766693978712768830[318] = 0;
   out_2766693978712768830[319] = 0;
   out_2766693978712768830[320] = 0;
   out_2766693978712768830[321] = 0;
   out_2766693978712768830[322] = 0;
   out_2766693978712768830[323] = 1;
}
void h_4(double *state, double *unused, double *out_1599680563156856021) {
   out_1599680563156856021[0] = state[6] + state[9];
   out_1599680563156856021[1] = state[7] + state[10];
   out_1599680563156856021[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_7231728965018950413) {
   out_7231728965018950413[0] = 0;
   out_7231728965018950413[1] = 0;
   out_7231728965018950413[2] = 0;
   out_7231728965018950413[3] = 0;
   out_7231728965018950413[4] = 0;
   out_7231728965018950413[5] = 0;
   out_7231728965018950413[6] = 1;
   out_7231728965018950413[7] = 0;
   out_7231728965018950413[8] = 0;
   out_7231728965018950413[9] = 1;
   out_7231728965018950413[10] = 0;
   out_7231728965018950413[11] = 0;
   out_7231728965018950413[12] = 0;
   out_7231728965018950413[13] = 0;
   out_7231728965018950413[14] = 0;
   out_7231728965018950413[15] = 0;
   out_7231728965018950413[16] = 0;
   out_7231728965018950413[17] = 0;
   out_7231728965018950413[18] = 0;
   out_7231728965018950413[19] = 0;
   out_7231728965018950413[20] = 0;
   out_7231728965018950413[21] = 0;
   out_7231728965018950413[22] = 0;
   out_7231728965018950413[23] = 0;
   out_7231728965018950413[24] = 0;
   out_7231728965018950413[25] = 1;
   out_7231728965018950413[26] = 0;
   out_7231728965018950413[27] = 0;
   out_7231728965018950413[28] = 1;
   out_7231728965018950413[29] = 0;
   out_7231728965018950413[30] = 0;
   out_7231728965018950413[31] = 0;
   out_7231728965018950413[32] = 0;
   out_7231728965018950413[33] = 0;
   out_7231728965018950413[34] = 0;
   out_7231728965018950413[35] = 0;
   out_7231728965018950413[36] = 0;
   out_7231728965018950413[37] = 0;
   out_7231728965018950413[38] = 0;
   out_7231728965018950413[39] = 0;
   out_7231728965018950413[40] = 0;
   out_7231728965018950413[41] = 0;
   out_7231728965018950413[42] = 0;
   out_7231728965018950413[43] = 0;
   out_7231728965018950413[44] = 1;
   out_7231728965018950413[45] = 0;
   out_7231728965018950413[46] = 0;
   out_7231728965018950413[47] = 1;
   out_7231728965018950413[48] = 0;
   out_7231728965018950413[49] = 0;
   out_7231728965018950413[50] = 0;
   out_7231728965018950413[51] = 0;
   out_7231728965018950413[52] = 0;
   out_7231728965018950413[53] = 0;
}
void h_10(double *state, double *unused, double *out_7567311036571857577) {
   out_7567311036571857577[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_7567311036571857577[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_7567311036571857577[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_5048638455396999194) {
   out_5048638455396999194[0] = 0;
   out_5048638455396999194[1] = 9.8100000000000005*cos(state[1]);
   out_5048638455396999194[2] = 0;
   out_5048638455396999194[3] = 0;
   out_5048638455396999194[4] = -state[8];
   out_5048638455396999194[5] = state[7];
   out_5048638455396999194[6] = 0;
   out_5048638455396999194[7] = state[5];
   out_5048638455396999194[8] = -state[4];
   out_5048638455396999194[9] = 0;
   out_5048638455396999194[10] = 0;
   out_5048638455396999194[11] = 0;
   out_5048638455396999194[12] = 1;
   out_5048638455396999194[13] = 0;
   out_5048638455396999194[14] = 0;
   out_5048638455396999194[15] = 1;
   out_5048638455396999194[16] = 0;
   out_5048638455396999194[17] = 0;
   out_5048638455396999194[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_5048638455396999194[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_5048638455396999194[20] = 0;
   out_5048638455396999194[21] = state[8];
   out_5048638455396999194[22] = 0;
   out_5048638455396999194[23] = -state[6];
   out_5048638455396999194[24] = -state[5];
   out_5048638455396999194[25] = 0;
   out_5048638455396999194[26] = state[3];
   out_5048638455396999194[27] = 0;
   out_5048638455396999194[28] = 0;
   out_5048638455396999194[29] = 0;
   out_5048638455396999194[30] = 0;
   out_5048638455396999194[31] = 1;
   out_5048638455396999194[32] = 0;
   out_5048638455396999194[33] = 0;
   out_5048638455396999194[34] = 1;
   out_5048638455396999194[35] = 0;
   out_5048638455396999194[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_5048638455396999194[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_5048638455396999194[38] = 0;
   out_5048638455396999194[39] = -state[7];
   out_5048638455396999194[40] = state[6];
   out_5048638455396999194[41] = 0;
   out_5048638455396999194[42] = state[4];
   out_5048638455396999194[43] = -state[3];
   out_5048638455396999194[44] = 0;
   out_5048638455396999194[45] = 0;
   out_5048638455396999194[46] = 0;
   out_5048638455396999194[47] = 0;
   out_5048638455396999194[48] = 0;
   out_5048638455396999194[49] = 0;
   out_5048638455396999194[50] = 1;
   out_5048638455396999194[51] = 0;
   out_5048638455396999194[52] = 0;
   out_5048638455396999194[53] = 1;
}
void h_13(double *state, double *unused, double *out_178551655320590309) {
   out_178551655320590309[0] = state[3];
   out_178551655320590309[1] = state[4];
   out_178551655320590309[2] = state[5];
}
void H_13(double *state, double *unused, double *out_4019455139686617612) {
   out_4019455139686617612[0] = 0;
   out_4019455139686617612[1] = 0;
   out_4019455139686617612[2] = 0;
   out_4019455139686617612[3] = 1;
   out_4019455139686617612[4] = 0;
   out_4019455139686617612[5] = 0;
   out_4019455139686617612[6] = 0;
   out_4019455139686617612[7] = 0;
   out_4019455139686617612[8] = 0;
   out_4019455139686617612[9] = 0;
   out_4019455139686617612[10] = 0;
   out_4019455139686617612[11] = 0;
   out_4019455139686617612[12] = 0;
   out_4019455139686617612[13] = 0;
   out_4019455139686617612[14] = 0;
   out_4019455139686617612[15] = 0;
   out_4019455139686617612[16] = 0;
   out_4019455139686617612[17] = 0;
   out_4019455139686617612[18] = 0;
   out_4019455139686617612[19] = 0;
   out_4019455139686617612[20] = 0;
   out_4019455139686617612[21] = 0;
   out_4019455139686617612[22] = 1;
   out_4019455139686617612[23] = 0;
   out_4019455139686617612[24] = 0;
   out_4019455139686617612[25] = 0;
   out_4019455139686617612[26] = 0;
   out_4019455139686617612[27] = 0;
   out_4019455139686617612[28] = 0;
   out_4019455139686617612[29] = 0;
   out_4019455139686617612[30] = 0;
   out_4019455139686617612[31] = 0;
   out_4019455139686617612[32] = 0;
   out_4019455139686617612[33] = 0;
   out_4019455139686617612[34] = 0;
   out_4019455139686617612[35] = 0;
   out_4019455139686617612[36] = 0;
   out_4019455139686617612[37] = 0;
   out_4019455139686617612[38] = 0;
   out_4019455139686617612[39] = 0;
   out_4019455139686617612[40] = 0;
   out_4019455139686617612[41] = 1;
   out_4019455139686617612[42] = 0;
   out_4019455139686617612[43] = 0;
   out_4019455139686617612[44] = 0;
   out_4019455139686617612[45] = 0;
   out_4019455139686617612[46] = 0;
   out_4019455139686617612[47] = 0;
   out_4019455139686617612[48] = 0;
   out_4019455139686617612[49] = 0;
   out_4019455139686617612[50] = 0;
   out_4019455139686617612[51] = 0;
   out_4019455139686617612[52] = 0;
   out_4019455139686617612[53] = 0;
}
void h_14(double *state, double *unused, double *out_3751244397875504179) {
   out_3751244397875504179[0] = state[6];
   out_3751244397875504179[1] = state[7];
   out_3751244397875504179[2] = state[8];
}
void H_14(double *state, double *unused, double *out_3268488108679465884) {
   out_3268488108679465884[0] = 0;
   out_3268488108679465884[1] = 0;
   out_3268488108679465884[2] = 0;
   out_3268488108679465884[3] = 0;
   out_3268488108679465884[4] = 0;
   out_3268488108679465884[5] = 0;
   out_3268488108679465884[6] = 1;
   out_3268488108679465884[7] = 0;
   out_3268488108679465884[8] = 0;
   out_3268488108679465884[9] = 0;
   out_3268488108679465884[10] = 0;
   out_3268488108679465884[11] = 0;
   out_3268488108679465884[12] = 0;
   out_3268488108679465884[13] = 0;
   out_3268488108679465884[14] = 0;
   out_3268488108679465884[15] = 0;
   out_3268488108679465884[16] = 0;
   out_3268488108679465884[17] = 0;
   out_3268488108679465884[18] = 0;
   out_3268488108679465884[19] = 0;
   out_3268488108679465884[20] = 0;
   out_3268488108679465884[21] = 0;
   out_3268488108679465884[22] = 0;
   out_3268488108679465884[23] = 0;
   out_3268488108679465884[24] = 0;
   out_3268488108679465884[25] = 1;
   out_3268488108679465884[26] = 0;
   out_3268488108679465884[27] = 0;
   out_3268488108679465884[28] = 0;
   out_3268488108679465884[29] = 0;
   out_3268488108679465884[30] = 0;
   out_3268488108679465884[31] = 0;
   out_3268488108679465884[32] = 0;
   out_3268488108679465884[33] = 0;
   out_3268488108679465884[34] = 0;
   out_3268488108679465884[35] = 0;
   out_3268488108679465884[36] = 0;
   out_3268488108679465884[37] = 0;
   out_3268488108679465884[38] = 0;
   out_3268488108679465884[39] = 0;
   out_3268488108679465884[40] = 0;
   out_3268488108679465884[41] = 0;
   out_3268488108679465884[42] = 0;
   out_3268488108679465884[43] = 0;
   out_3268488108679465884[44] = 1;
   out_3268488108679465884[45] = 0;
   out_3268488108679465884[46] = 0;
   out_3268488108679465884[47] = 0;
   out_3268488108679465884[48] = 0;
   out_3268488108679465884[49] = 0;
   out_3268488108679465884[50] = 0;
   out_3268488108679465884[51] = 0;
   out_3268488108679465884[52] = 0;
   out_3268488108679465884[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_6943669684353992040) {
  err_fun(nom_x, delta_x, out_6943669684353992040);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1323727608764158313) {
  inv_err_fun(nom_x, true_x, out_1323727608764158313);
}
void pose_H_mod_fun(double *state, double *out_1383647158266991692) {
  H_mod_fun(state, out_1383647158266991692);
}
void pose_f_fun(double *state, double dt, double *out_1299352503944812947) {
  f_fun(state,  dt, out_1299352503944812947);
}
void pose_F_fun(double *state, double dt, double *out_2766693978712768830) {
  F_fun(state,  dt, out_2766693978712768830);
}
void pose_h_4(double *state, double *unused, double *out_1599680563156856021) {
  h_4(state, unused, out_1599680563156856021);
}
void pose_H_4(double *state, double *unused, double *out_7231728965018950413) {
  H_4(state, unused, out_7231728965018950413);
}
void pose_h_10(double *state, double *unused, double *out_7567311036571857577) {
  h_10(state, unused, out_7567311036571857577);
}
void pose_H_10(double *state, double *unused, double *out_5048638455396999194) {
  H_10(state, unused, out_5048638455396999194);
}
void pose_h_13(double *state, double *unused, double *out_178551655320590309) {
  h_13(state, unused, out_178551655320590309);
}
void pose_H_13(double *state, double *unused, double *out_4019455139686617612) {
  H_13(state, unused, out_4019455139686617612);
}
void pose_h_14(double *state, double *unused, double *out_3751244397875504179) {
  h_14(state, unused, out_3751244397875504179);
}
void pose_H_14(double *state, double *unused, double *out_3268488108679465884) {
  H_14(state, unused, out_3268488108679465884);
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
