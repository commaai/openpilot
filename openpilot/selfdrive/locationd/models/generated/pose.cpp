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
void err_fun(double *nom_x, double *delta_x, double *out_5021990848848308478) {
   out_5021990848848308478[0] = delta_x[0] + nom_x[0];
   out_5021990848848308478[1] = delta_x[1] + nom_x[1];
   out_5021990848848308478[2] = delta_x[2] + nom_x[2];
   out_5021990848848308478[3] = delta_x[3] + nom_x[3];
   out_5021990848848308478[4] = delta_x[4] + nom_x[4];
   out_5021990848848308478[5] = delta_x[5] + nom_x[5];
   out_5021990848848308478[6] = delta_x[6] + nom_x[6];
   out_5021990848848308478[7] = delta_x[7] + nom_x[7];
   out_5021990848848308478[8] = delta_x[8] + nom_x[8];
   out_5021990848848308478[9] = delta_x[9] + nom_x[9];
   out_5021990848848308478[10] = delta_x[10] + nom_x[10];
   out_5021990848848308478[11] = delta_x[11] + nom_x[11];
   out_5021990848848308478[12] = delta_x[12] + nom_x[12];
   out_5021990848848308478[13] = delta_x[13] + nom_x[13];
   out_5021990848848308478[14] = delta_x[14] + nom_x[14];
   out_5021990848848308478[15] = delta_x[15] + nom_x[15];
   out_5021990848848308478[16] = delta_x[16] + nom_x[16];
   out_5021990848848308478[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_5839460376867559430) {
   out_5839460376867559430[0] = -nom_x[0] + true_x[0];
   out_5839460376867559430[1] = -nom_x[1] + true_x[1];
   out_5839460376867559430[2] = -nom_x[2] + true_x[2];
   out_5839460376867559430[3] = -nom_x[3] + true_x[3];
   out_5839460376867559430[4] = -nom_x[4] + true_x[4];
   out_5839460376867559430[5] = -nom_x[5] + true_x[5];
   out_5839460376867559430[6] = -nom_x[6] + true_x[6];
   out_5839460376867559430[7] = -nom_x[7] + true_x[7];
   out_5839460376867559430[8] = -nom_x[8] + true_x[8];
   out_5839460376867559430[9] = -nom_x[9] + true_x[9];
   out_5839460376867559430[10] = -nom_x[10] + true_x[10];
   out_5839460376867559430[11] = -nom_x[11] + true_x[11];
   out_5839460376867559430[12] = -nom_x[12] + true_x[12];
   out_5839460376867559430[13] = -nom_x[13] + true_x[13];
   out_5839460376867559430[14] = -nom_x[14] + true_x[14];
   out_5839460376867559430[15] = -nom_x[15] + true_x[15];
   out_5839460376867559430[16] = -nom_x[16] + true_x[16];
   out_5839460376867559430[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_8152012369541025366) {
   out_8152012369541025366[0] = 1.0;
   out_8152012369541025366[1] = 0.0;
   out_8152012369541025366[2] = 0.0;
   out_8152012369541025366[3] = 0.0;
   out_8152012369541025366[4] = 0.0;
   out_8152012369541025366[5] = 0.0;
   out_8152012369541025366[6] = 0.0;
   out_8152012369541025366[7] = 0.0;
   out_8152012369541025366[8] = 0.0;
   out_8152012369541025366[9] = 0.0;
   out_8152012369541025366[10] = 0.0;
   out_8152012369541025366[11] = 0.0;
   out_8152012369541025366[12] = 0.0;
   out_8152012369541025366[13] = 0.0;
   out_8152012369541025366[14] = 0.0;
   out_8152012369541025366[15] = 0.0;
   out_8152012369541025366[16] = 0.0;
   out_8152012369541025366[17] = 0.0;
   out_8152012369541025366[18] = 0.0;
   out_8152012369541025366[19] = 1.0;
   out_8152012369541025366[20] = 0.0;
   out_8152012369541025366[21] = 0.0;
   out_8152012369541025366[22] = 0.0;
   out_8152012369541025366[23] = 0.0;
   out_8152012369541025366[24] = 0.0;
   out_8152012369541025366[25] = 0.0;
   out_8152012369541025366[26] = 0.0;
   out_8152012369541025366[27] = 0.0;
   out_8152012369541025366[28] = 0.0;
   out_8152012369541025366[29] = 0.0;
   out_8152012369541025366[30] = 0.0;
   out_8152012369541025366[31] = 0.0;
   out_8152012369541025366[32] = 0.0;
   out_8152012369541025366[33] = 0.0;
   out_8152012369541025366[34] = 0.0;
   out_8152012369541025366[35] = 0.0;
   out_8152012369541025366[36] = 0.0;
   out_8152012369541025366[37] = 0.0;
   out_8152012369541025366[38] = 1.0;
   out_8152012369541025366[39] = 0.0;
   out_8152012369541025366[40] = 0.0;
   out_8152012369541025366[41] = 0.0;
   out_8152012369541025366[42] = 0.0;
   out_8152012369541025366[43] = 0.0;
   out_8152012369541025366[44] = 0.0;
   out_8152012369541025366[45] = 0.0;
   out_8152012369541025366[46] = 0.0;
   out_8152012369541025366[47] = 0.0;
   out_8152012369541025366[48] = 0.0;
   out_8152012369541025366[49] = 0.0;
   out_8152012369541025366[50] = 0.0;
   out_8152012369541025366[51] = 0.0;
   out_8152012369541025366[52] = 0.0;
   out_8152012369541025366[53] = 0.0;
   out_8152012369541025366[54] = 0.0;
   out_8152012369541025366[55] = 0.0;
   out_8152012369541025366[56] = 0.0;
   out_8152012369541025366[57] = 1.0;
   out_8152012369541025366[58] = 0.0;
   out_8152012369541025366[59] = 0.0;
   out_8152012369541025366[60] = 0.0;
   out_8152012369541025366[61] = 0.0;
   out_8152012369541025366[62] = 0.0;
   out_8152012369541025366[63] = 0.0;
   out_8152012369541025366[64] = 0.0;
   out_8152012369541025366[65] = 0.0;
   out_8152012369541025366[66] = 0.0;
   out_8152012369541025366[67] = 0.0;
   out_8152012369541025366[68] = 0.0;
   out_8152012369541025366[69] = 0.0;
   out_8152012369541025366[70] = 0.0;
   out_8152012369541025366[71] = 0.0;
   out_8152012369541025366[72] = 0.0;
   out_8152012369541025366[73] = 0.0;
   out_8152012369541025366[74] = 0.0;
   out_8152012369541025366[75] = 0.0;
   out_8152012369541025366[76] = 1.0;
   out_8152012369541025366[77] = 0.0;
   out_8152012369541025366[78] = 0.0;
   out_8152012369541025366[79] = 0.0;
   out_8152012369541025366[80] = 0.0;
   out_8152012369541025366[81] = 0.0;
   out_8152012369541025366[82] = 0.0;
   out_8152012369541025366[83] = 0.0;
   out_8152012369541025366[84] = 0.0;
   out_8152012369541025366[85] = 0.0;
   out_8152012369541025366[86] = 0.0;
   out_8152012369541025366[87] = 0.0;
   out_8152012369541025366[88] = 0.0;
   out_8152012369541025366[89] = 0.0;
   out_8152012369541025366[90] = 0.0;
   out_8152012369541025366[91] = 0.0;
   out_8152012369541025366[92] = 0.0;
   out_8152012369541025366[93] = 0.0;
   out_8152012369541025366[94] = 0.0;
   out_8152012369541025366[95] = 1.0;
   out_8152012369541025366[96] = 0.0;
   out_8152012369541025366[97] = 0.0;
   out_8152012369541025366[98] = 0.0;
   out_8152012369541025366[99] = 0.0;
   out_8152012369541025366[100] = 0.0;
   out_8152012369541025366[101] = 0.0;
   out_8152012369541025366[102] = 0.0;
   out_8152012369541025366[103] = 0.0;
   out_8152012369541025366[104] = 0.0;
   out_8152012369541025366[105] = 0.0;
   out_8152012369541025366[106] = 0.0;
   out_8152012369541025366[107] = 0.0;
   out_8152012369541025366[108] = 0.0;
   out_8152012369541025366[109] = 0.0;
   out_8152012369541025366[110] = 0.0;
   out_8152012369541025366[111] = 0.0;
   out_8152012369541025366[112] = 0.0;
   out_8152012369541025366[113] = 0.0;
   out_8152012369541025366[114] = 1.0;
   out_8152012369541025366[115] = 0.0;
   out_8152012369541025366[116] = 0.0;
   out_8152012369541025366[117] = 0.0;
   out_8152012369541025366[118] = 0.0;
   out_8152012369541025366[119] = 0.0;
   out_8152012369541025366[120] = 0.0;
   out_8152012369541025366[121] = 0.0;
   out_8152012369541025366[122] = 0.0;
   out_8152012369541025366[123] = 0.0;
   out_8152012369541025366[124] = 0.0;
   out_8152012369541025366[125] = 0.0;
   out_8152012369541025366[126] = 0.0;
   out_8152012369541025366[127] = 0.0;
   out_8152012369541025366[128] = 0.0;
   out_8152012369541025366[129] = 0.0;
   out_8152012369541025366[130] = 0.0;
   out_8152012369541025366[131] = 0.0;
   out_8152012369541025366[132] = 0.0;
   out_8152012369541025366[133] = 1.0;
   out_8152012369541025366[134] = 0.0;
   out_8152012369541025366[135] = 0.0;
   out_8152012369541025366[136] = 0.0;
   out_8152012369541025366[137] = 0.0;
   out_8152012369541025366[138] = 0.0;
   out_8152012369541025366[139] = 0.0;
   out_8152012369541025366[140] = 0.0;
   out_8152012369541025366[141] = 0.0;
   out_8152012369541025366[142] = 0.0;
   out_8152012369541025366[143] = 0.0;
   out_8152012369541025366[144] = 0.0;
   out_8152012369541025366[145] = 0.0;
   out_8152012369541025366[146] = 0.0;
   out_8152012369541025366[147] = 0.0;
   out_8152012369541025366[148] = 0.0;
   out_8152012369541025366[149] = 0.0;
   out_8152012369541025366[150] = 0.0;
   out_8152012369541025366[151] = 0.0;
   out_8152012369541025366[152] = 1.0;
   out_8152012369541025366[153] = 0.0;
   out_8152012369541025366[154] = 0.0;
   out_8152012369541025366[155] = 0.0;
   out_8152012369541025366[156] = 0.0;
   out_8152012369541025366[157] = 0.0;
   out_8152012369541025366[158] = 0.0;
   out_8152012369541025366[159] = 0.0;
   out_8152012369541025366[160] = 0.0;
   out_8152012369541025366[161] = 0.0;
   out_8152012369541025366[162] = 0.0;
   out_8152012369541025366[163] = 0.0;
   out_8152012369541025366[164] = 0.0;
   out_8152012369541025366[165] = 0.0;
   out_8152012369541025366[166] = 0.0;
   out_8152012369541025366[167] = 0.0;
   out_8152012369541025366[168] = 0.0;
   out_8152012369541025366[169] = 0.0;
   out_8152012369541025366[170] = 0.0;
   out_8152012369541025366[171] = 1.0;
   out_8152012369541025366[172] = 0.0;
   out_8152012369541025366[173] = 0.0;
   out_8152012369541025366[174] = 0.0;
   out_8152012369541025366[175] = 0.0;
   out_8152012369541025366[176] = 0.0;
   out_8152012369541025366[177] = 0.0;
   out_8152012369541025366[178] = 0.0;
   out_8152012369541025366[179] = 0.0;
   out_8152012369541025366[180] = 0.0;
   out_8152012369541025366[181] = 0.0;
   out_8152012369541025366[182] = 0.0;
   out_8152012369541025366[183] = 0.0;
   out_8152012369541025366[184] = 0.0;
   out_8152012369541025366[185] = 0.0;
   out_8152012369541025366[186] = 0.0;
   out_8152012369541025366[187] = 0.0;
   out_8152012369541025366[188] = 0.0;
   out_8152012369541025366[189] = 0.0;
   out_8152012369541025366[190] = 1.0;
   out_8152012369541025366[191] = 0.0;
   out_8152012369541025366[192] = 0.0;
   out_8152012369541025366[193] = 0.0;
   out_8152012369541025366[194] = 0.0;
   out_8152012369541025366[195] = 0.0;
   out_8152012369541025366[196] = 0.0;
   out_8152012369541025366[197] = 0.0;
   out_8152012369541025366[198] = 0.0;
   out_8152012369541025366[199] = 0.0;
   out_8152012369541025366[200] = 0.0;
   out_8152012369541025366[201] = 0.0;
   out_8152012369541025366[202] = 0.0;
   out_8152012369541025366[203] = 0.0;
   out_8152012369541025366[204] = 0.0;
   out_8152012369541025366[205] = 0.0;
   out_8152012369541025366[206] = 0.0;
   out_8152012369541025366[207] = 0.0;
   out_8152012369541025366[208] = 0.0;
   out_8152012369541025366[209] = 1.0;
   out_8152012369541025366[210] = 0.0;
   out_8152012369541025366[211] = 0.0;
   out_8152012369541025366[212] = 0.0;
   out_8152012369541025366[213] = 0.0;
   out_8152012369541025366[214] = 0.0;
   out_8152012369541025366[215] = 0.0;
   out_8152012369541025366[216] = 0.0;
   out_8152012369541025366[217] = 0.0;
   out_8152012369541025366[218] = 0.0;
   out_8152012369541025366[219] = 0.0;
   out_8152012369541025366[220] = 0.0;
   out_8152012369541025366[221] = 0.0;
   out_8152012369541025366[222] = 0.0;
   out_8152012369541025366[223] = 0.0;
   out_8152012369541025366[224] = 0.0;
   out_8152012369541025366[225] = 0.0;
   out_8152012369541025366[226] = 0.0;
   out_8152012369541025366[227] = 0.0;
   out_8152012369541025366[228] = 1.0;
   out_8152012369541025366[229] = 0.0;
   out_8152012369541025366[230] = 0.0;
   out_8152012369541025366[231] = 0.0;
   out_8152012369541025366[232] = 0.0;
   out_8152012369541025366[233] = 0.0;
   out_8152012369541025366[234] = 0.0;
   out_8152012369541025366[235] = 0.0;
   out_8152012369541025366[236] = 0.0;
   out_8152012369541025366[237] = 0.0;
   out_8152012369541025366[238] = 0.0;
   out_8152012369541025366[239] = 0.0;
   out_8152012369541025366[240] = 0.0;
   out_8152012369541025366[241] = 0.0;
   out_8152012369541025366[242] = 0.0;
   out_8152012369541025366[243] = 0.0;
   out_8152012369541025366[244] = 0.0;
   out_8152012369541025366[245] = 0.0;
   out_8152012369541025366[246] = 0.0;
   out_8152012369541025366[247] = 1.0;
   out_8152012369541025366[248] = 0.0;
   out_8152012369541025366[249] = 0.0;
   out_8152012369541025366[250] = 0.0;
   out_8152012369541025366[251] = 0.0;
   out_8152012369541025366[252] = 0.0;
   out_8152012369541025366[253] = 0.0;
   out_8152012369541025366[254] = 0.0;
   out_8152012369541025366[255] = 0.0;
   out_8152012369541025366[256] = 0.0;
   out_8152012369541025366[257] = 0.0;
   out_8152012369541025366[258] = 0.0;
   out_8152012369541025366[259] = 0.0;
   out_8152012369541025366[260] = 0.0;
   out_8152012369541025366[261] = 0.0;
   out_8152012369541025366[262] = 0.0;
   out_8152012369541025366[263] = 0.0;
   out_8152012369541025366[264] = 0.0;
   out_8152012369541025366[265] = 0.0;
   out_8152012369541025366[266] = 1.0;
   out_8152012369541025366[267] = 0.0;
   out_8152012369541025366[268] = 0.0;
   out_8152012369541025366[269] = 0.0;
   out_8152012369541025366[270] = 0.0;
   out_8152012369541025366[271] = 0.0;
   out_8152012369541025366[272] = 0.0;
   out_8152012369541025366[273] = 0.0;
   out_8152012369541025366[274] = 0.0;
   out_8152012369541025366[275] = 0.0;
   out_8152012369541025366[276] = 0.0;
   out_8152012369541025366[277] = 0.0;
   out_8152012369541025366[278] = 0.0;
   out_8152012369541025366[279] = 0.0;
   out_8152012369541025366[280] = 0.0;
   out_8152012369541025366[281] = 0.0;
   out_8152012369541025366[282] = 0.0;
   out_8152012369541025366[283] = 0.0;
   out_8152012369541025366[284] = 0.0;
   out_8152012369541025366[285] = 1.0;
   out_8152012369541025366[286] = 0.0;
   out_8152012369541025366[287] = 0.0;
   out_8152012369541025366[288] = 0.0;
   out_8152012369541025366[289] = 0.0;
   out_8152012369541025366[290] = 0.0;
   out_8152012369541025366[291] = 0.0;
   out_8152012369541025366[292] = 0.0;
   out_8152012369541025366[293] = 0.0;
   out_8152012369541025366[294] = 0.0;
   out_8152012369541025366[295] = 0.0;
   out_8152012369541025366[296] = 0.0;
   out_8152012369541025366[297] = 0.0;
   out_8152012369541025366[298] = 0.0;
   out_8152012369541025366[299] = 0.0;
   out_8152012369541025366[300] = 0.0;
   out_8152012369541025366[301] = 0.0;
   out_8152012369541025366[302] = 0.0;
   out_8152012369541025366[303] = 0.0;
   out_8152012369541025366[304] = 1.0;
   out_8152012369541025366[305] = 0.0;
   out_8152012369541025366[306] = 0.0;
   out_8152012369541025366[307] = 0.0;
   out_8152012369541025366[308] = 0.0;
   out_8152012369541025366[309] = 0.0;
   out_8152012369541025366[310] = 0.0;
   out_8152012369541025366[311] = 0.0;
   out_8152012369541025366[312] = 0.0;
   out_8152012369541025366[313] = 0.0;
   out_8152012369541025366[314] = 0.0;
   out_8152012369541025366[315] = 0.0;
   out_8152012369541025366[316] = 0.0;
   out_8152012369541025366[317] = 0.0;
   out_8152012369541025366[318] = 0.0;
   out_8152012369541025366[319] = 0.0;
   out_8152012369541025366[320] = 0.0;
   out_8152012369541025366[321] = 0.0;
   out_8152012369541025366[322] = 0.0;
   out_8152012369541025366[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_8228077410939529521) {
   out_8228077410939529521[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_8228077410939529521[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_8228077410939529521[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_8228077410939529521[3] = dt*state[12] + state[3];
   out_8228077410939529521[4] = dt*state[13] + state[4];
   out_8228077410939529521[5] = dt*state[14] + state[5];
   out_8228077410939529521[6] = state[6];
   out_8228077410939529521[7] = state[7];
   out_8228077410939529521[8] = state[8];
   out_8228077410939529521[9] = state[9];
   out_8228077410939529521[10] = state[10];
   out_8228077410939529521[11] = state[11];
   out_8228077410939529521[12] = state[12];
   out_8228077410939529521[13] = state[13];
   out_8228077410939529521[14] = state[14];
   out_8228077410939529521[15] = state[15];
   out_8228077410939529521[16] = state[16];
   out_8228077410939529521[17] = state[17];
}
void F_fun(double *state, double dt, double *out_1512246868147386489) {
   out_1512246868147386489[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1512246868147386489[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1512246868147386489[2] = 0;
   out_1512246868147386489[3] = 0;
   out_1512246868147386489[4] = 0;
   out_1512246868147386489[5] = 0;
   out_1512246868147386489[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1512246868147386489[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1512246868147386489[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1512246868147386489[9] = 0;
   out_1512246868147386489[10] = 0;
   out_1512246868147386489[11] = 0;
   out_1512246868147386489[12] = 0;
   out_1512246868147386489[13] = 0;
   out_1512246868147386489[14] = 0;
   out_1512246868147386489[15] = 0;
   out_1512246868147386489[16] = 0;
   out_1512246868147386489[17] = 0;
   out_1512246868147386489[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1512246868147386489[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1512246868147386489[20] = 0;
   out_1512246868147386489[21] = 0;
   out_1512246868147386489[22] = 0;
   out_1512246868147386489[23] = 0;
   out_1512246868147386489[24] = 0;
   out_1512246868147386489[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1512246868147386489[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1512246868147386489[27] = 0;
   out_1512246868147386489[28] = 0;
   out_1512246868147386489[29] = 0;
   out_1512246868147386489[30] = 0;
   out_1512246868147386489[31] = 0;
   out_1512246868147386489[32] = 0;
   out_1512246868147386489[33] = 0;
   out_1512246868147386489[34] = 0;
   out_1512246868147386489[35] = 0;
   out_1512246868147386489[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1512246868147386489[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1512246868147386489[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1512246868147386489[39] = 0;
   out_1512246868147386489[40] = 0;
   out_1512246868147386489[41] = 0;
   out_1512246868147386489[42] = 0;
   out_1512246868147386489[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1512246868147386489[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1512246868147386489[45] = 0;
   out_1512246868147386489[46] = 0;
   out_1512246868147386489[47] = 0;
   out_1512246868147386489[48] = 0;
   out_1512246868147386489[49] = 0;
   out_1512246868147386489[50] = 0;
   out_1512246868147386489[51] = 0;
   out_1512246868147386489[52] = 0;
   out_1512246868147386489[53] = 0;
   out_1512246868147386489[54] = 0;
   out_1512246868147386489[55] = 0;
   out_1512246868147386489[56] = 0;
   out_1512246868147386489[57] = 1;
   out_1512246868147386489[58] = 0;
   out_1512246868147386489[59] = 0;
   out_1512246868147386489[60] = 0;
   out_1512246868147386489[61] = 0;
   out_1512246868147386489[62] = 0;
   out_1512246868147386489[63] = 0;
   out_1512246868147386489[64] = 0;
   out_1512246868147386489[65] = 0;
   out_1512246868147386489[66] = dt;
   out_1512246868147386489[67] = 0;
   out_1512246868147386489[68] = 0;
   out_1512246868147386489[69] = 0;
   out_1512246868147386489[70] = 0;
   out_1512246868147386489[71] = 0;
   out_1512246868147386489[72] = 0;
   out_1512246868147386489[73] = 0;
   out_1512246868147386489[74] = 0;
   out_1512246868147386489[75] = 0;
   out_1512246868147386489[76] = 1;
   out_1512246868147386489[77] = 0;
   out_1512246868147386489[78] = 0;
   out_1512246868147386489[79] = 0;
   out_1512246868147386489[80] = 0;
   out_1512246868147386489[81] = 0;
   out_1512246868147386489[82] = 0;
   out_1512246868147386489[83] = 0;
   out_1512246868147386489[84] = 0;
   out_1512246868147386489[85] = dt;
   out_1512246868147386489[86] = 0;
   out_1512246868147386489[87] = 0;
   out_1512246868147386489[88] = 0;
   out_1512246868147386489[89] = 0;
   out_1512246868147386489[90] = 0;
   out_1512246868147386489[91] = 0;
   out_1512246868147386489[92] = 0;
   out_1512246868147386489[93] = 0;
   out_1512246868147386489[94] = 0;
   out_1512246868147386489[95] = 1;
   out_1512246868147386489[96] = 0;
   out_1512246868147386489[97] = 0;
   out_1512246868147386489[98] = 0;
   out_1512246868147386489[99] = 0;
   out_1512246868147386489[100] = 0;
   out_1512246868147386489[101] = 0;
   out_1512246868147386489[102] = 0;
   out_1512246868147386489[103] = 0;
   out_1512246868147386489[104] = dt;
   out_1512246868147386489[105] = 0;
   out_1512246868147386489[106] = 0;
   out_1512246868147386489[107] = 0;
   out_1512246868147386489[108] = 0;
   out_1512246868147386489[109] = 0;
   out_1512246868147386489[110] = 0;
   out_1512246868147386489[111] = 0;
   out_1512246868147386489[112] = 0;
   out_1512246868147386489[113] = 0;
   out_1512246868147386489[114] = 1;
   out_1512246868147386489[115] = 0;
   out_1512246868147386489[116] = 0;
   out_1512246868147386489[117] = 0;
   out_1512246868147386489[118] = 0;
   out_1512246868147386489[119] = 0;
   out_1512246868147386489[120] = 0;
   out_1512246868147386489[121] = 0;
   out_1512246868147386489[122] = 0;
   out_1512246868147386489[123] = 0;
   out_1512246868147386489[124] = 0;
   out_1512246868147386489[125] = 0;
   out_1512246868147386489[126] = 0;
   out_1512246868147386489[127] = 0;
   out_1512246868147386489[128] = 0;
   out_1512246868147386489[129] = 0;
   out_1512246868147386489[130] = 0;
   out_1512246868147386489[131] = 0;
   out_1512246868147386489[132] = 0;
   out_1512246868147386489[133] = 1;
   out_1512246868147386489[134] = 0;
   out_1512246868147386489[135] = 0;
   out_1512246868147386489[136] = 0;
   out_1512246868147386489[137] = 0;
   out_1512246868147386489[138] = 0;
   out_1512246868147386489[139] = 0;
   out_1512246868147386489[140] = 0;
   out_1512246868147386489[141] = 0;
   out_1512246868147386489[142] = 0;
   out_1512246868147386489[143] = 0;
   out_1512246868147386489[144] = 0;
   out_1512246868147386489[145] = 0;
   out_1512246868147386489[146] = 0;
   out_1512246868147386489[147] = 0;
   out_1512246868147386489[148] = 0;
   out_1512246868147386489[149] = 0;
   out_1512246868147386489[150] = 0;
   out_1512246868147386489[151] = 0;
   out_1512246868147386489[152] = 1;
   out_1512246868147386489[153] = 0;
   out_1512246868147386489[154] = 0;
   out_1512246868147386489[155] = 0;
   out_1512246868147386489[156] = 0;
   out_1512246868147386489[157] = 0;
   out_1512246868147386489[158] = 0;
   out_1512246868147386489[159] = 0;
   out_1512246868147386489[160] = 0;
   out_1512246868147386489[161] = 0;
   out_1512246868147386489[162] = 0;
   out_1512246868147386489[163] = 0;
   out_1512246868147386489[164] = 0;
   out_1512246868147386489[165] = 0;
   out_1512246868147386489[166] = 0;
   out_1512246868147386489[167] = 0;
   out_1512246868147386489[168] = 0;
   out_1512246868147386489[169] = 0;
   out_1512246868147386489[170] = 0;
   out_1512246868147386489[171] = 1;
   out_1512246868147386489[172] = 0;
   out_1512246868147386489[173] = 0;
   out_1512246868147386489[174] = 0;
   out_1512246868147386489[175] = 0;
   out_1512246868147386489[176] = 0;
   out_1512246868147386489[177] = 0;
   out_1512246868147386489[178] = 0;
   out_1512246868147386489[179] = 0;
   out_1512246868147386489[180] = 0;
   out_1512246868147386489[181] = 0;
   out_1512246868147386489[182] = 0;
   out_1512246868147386489[183] = 0;
   out_1512246868147386489[184] = 0;
   out_1512246868147386489[185] = 0;
   out_1512246868147386489[186] = 0;
   out_1512246868147386489[187] = 0;
   out_1512246868147386489[188] = 0;
   out_1512246868147386489[189] = 0;
   out_1512246868147386489[190] = 1;
   out_1512246868147386489[191] = 0;
   out_1512246868147386489[192] = 0;
   out_1512246868147386489[193] = 0;
   out_1512246868147386489[194] = 0;
   out_1512246868147386489[195] = 0;
   out_1512246868147386489[196] = 0;
   out_1512246868147386489[197] = 0;
   out_1512246868147386489[198] = 0;
   out_1512246868147386489[199] = 0;
   out_1512246868147386489[200] = 0;
   out_1512246868147386489[201] = 0;
   out_1512246868147386489[202] = 0;
   out_1512246868147386489[203] = 0;
   out_1512246868147386489[204] = 0;
   out_1512246868147386489[205] = 0;
   out_1512246868147386489[206] = 0;
   out_1512246868147386489[207] = 0;
   out_1512246868147386489[208] = 0;
   out_1512246868147386489[209] = 1;
   out_1512246868147386489[210] = 0;
   out_1512246868147386489[211] = 0;
   out_1512246868147386489[212] = 0;
   out_1512246868147386489[213] = 0;
   out_1512246868147386489[214] = 0;
   out_1512246868147386489[215] = 0;
   out_1512246868147386489[216] = 0;
   out_1512246868147386489[217] = 0;
   out_1512246868147386489[218] = 0;
   out_1512246868147386489[219] = 0;
   out_1512246868147386489[220] = 0;
   out_1512246868147386489[221] = 0;
   out_1512246868147386489[222] = 0;
   out_1512246868147386489[223] = 0;
   out_1512246868147386489[224] = 0;
   out_1512246868147386489[225] = 0;
   out_1512246868147386489[226] = 0;
   out_1512246868147386489[227] = 0;
   out_1512246868147386489[228] = 1;
   out_1512246868147386489[229] = 0;
   out_1512246868147386489[230] = 0;
   out_1512246868147386489[231] = 0;
   out_1512246868147386489[232] = 0;
   out_1512246868147386489[233] = 0;
   out_1512246868147386489[234] = 0;
   out_1512246868147386489[235] = 0;
   out_1512246868147386489[236] = 0;
   out_1512246868147386489[237] = 0;
   out_1512246868147386489[238] = 0;
   out_1512246868147386489[239] = 0;
   out_1512246868147386489[240] = 0;
   out_1512246868147386489[241] = 0;
   out_1512246868147386489[242] = 0;
   out_1512246868147386489[243] = 0;
   out_1512246868147386489[244] = 0;
   out_1512246868147386489[245] = 0;
   out_1512246868147386489[246] = 0;
   out_1512246868147386489[247] = 1;
   out_1512246868147386489[248] = 0;
   out_1512246868147386489[249] = 0;
   out_1512246868147386489[250] = 0;
   out_1512246868147386489[251] = 0;
   out_1512246868147386489[252] = 0;
   out_1512246868147386489[253] = 0;
   out_1512246868147386489[254] = 0;
   out_1512246868147386489[255] = 0;
   out_1512246868147386489[256] = 0;
   out_1512246868147386489[257] = 0;
   out_1512246868147386489[258] = 0;
   out_1512246868147386489[259] = 0;
   out_1512246868147386489[260] = 0;
   out_1512246868147386489[261] = 0;
   out_1512246868147386489[262] = 0;
   out_1512246868147386489[263] = 0;
   out_1512246868147386489[264] = 0;
   out_1512246868147386489[265] = 0;
   out_1512246868147386489[266] = 1;
   out_1512246868147386489[267] = 0;
   out_1512246868147386489[268] = 0;
   out_1512246868147386489[269] = 0;
   out_1512246868147386489[270] = 0;
   out_1512246868147386489[271] = 0;
   out_1512246868147386489[272] = 0;
   out_1512246868147386489[273] = 0;
   out_1512246868147386489[274] = 0;
   out_1512246868147386489[275] = 0;
   out_1512246868147386489[276] = 0;
   out_1512246868147386489[277] = 0;
   out_1512246868147386489[278] = 0;
   out_1512246868147386489[279] = 0;
   out_1512246868147386489[280] = 0;
   out_1512246868147386489[281] = 0;
   out_1512246868147386489[282] = 0;
   out_1512246868147386489[283] = 0;
   out_1512246868147386489[284] = 0;
   out_1512246868147386489[285] = 1;
   out_1512246868147386489[286] = 0;
   out_1512246868147386489[287] = 0;
   out_1512246868147386489[288] = 0;
   out_1512246868147386489[289] = 0;
   out_1512246868147386489[290] = 0;
   out_1512246868147386489[291] = 0;
   out_1512246868147386489[292] = 0;
   out_1512246868147386489[293] = 0;
   out_1512246868147386489[294] = 0;
   out_1512246868147386489[295] = 0;
   out_1512246868147386489[296] = 0;
   out_1512246868147386489[297] = 0;
   out_1512246868147386489[298] = 0;
   out_1512246868147386489[299] = 0;
   out_1512246868147386489[300] = 0;
   out_1512246868147386489[301] = 0;
   out_1512246868147386489[302] = 0;
   out_1512246868147386489[303] = 0;
   out_1512246868147386489[304] = 1;
   out_1512246868147386489[305] = 0;
   out_1512246868147386489[306] = 0;
   out_1512246868147386489[307] = 0;
   out_1512246868147386489[308] = 0;
   out_1512246868147386489[309] = 0;
   out_1512246868147386489[310] = 0;
   out_1512246868147386489[311] = 0;
   out_1512246868147386489[312] = 0;
   out_1512246868147386489[313] = 0;
   out_1512246868147386489[314] = 0;
   out_1512246868147386489[315] = 0;
   out_1512246868147386489[316] = 0;
   out_1512246868147386489[317] = 0;
   out_1512246868147386489[318] = 0;
   out_1512246868147386489[319] = 0;
   out_1512246868147386489[320] = 0;
   out_1512246868147386489[321] = 0;
   out_1512246868147386489[322] = 0;
   out_1512246868147386489[323] = 1;
}
void h_4(double *state, double *unused, double *out_5673540491165465637) {
   out_5673540491165465637[0] = state[6] + state[9];
   out_5673540491165465637[1] = state[7] + state[10];
   out_5673540491165465637[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_1350370038110704908) {
   out_1350370038110704908[0] = 0;
   out_1350370038110704908[1] = 0;
   out_1350370038110704908[2] = 0;
   out_1350370038110704908[3] = 0;
   out_1350370038110704908[4] = 0;
   out_1350370038110704908[5] = 0;
   out_1350370038110704908[6] = 1;
   out_1350370038110704908[7] = 0;
   out_1350370038110704908[8] = 0;
   out_1350370038110704908[9] = 1;
   out_1350370038110704908[10] = 0;
   out_1350370038110704908[11] = 0;
   out_1350370038110704908[12] = 0;
   out_1350370038110704908[13] = 0;
   out_1350370038110704908[14] = 0;
   out_1350370038110704908[15] = 0;
   out_1350370038110704908[16] = 0;
   out_1350370038110704908[17] = 0;
   out_1350370038110704908[18] = 0;
   out_1350370038110704908[19] = 0;
   out_1350370038110704908[20] = 0;
   out_1350370038110704908[21] = 0;
   out_1350370038110704908[22] = 0;
   out_1350370038110704908[23] = 0;
   out_1350370038110704908[24] = 0;
   out_1350370038110704908[25] = 1;
   out_1350370038110704908[26] = 0;
   out_1350370038110704908[27] = 0;
   out_1350370038110704908[28] = 1;
   out_1350370038110704908[29] = 0;
   out_1350370038110704908[30] = 0;
   out_1350370038110704908[31] = 0;
   out_1350370038110704908[32] = 0;
   out_1350370038110704908[33] = 0;
   out_1350370038110704908[34] = 0;
   out_1350370038110704908[35] = 0;
   out_1350370038110704908[36] = 0;
   out_1350370038110704908[37] = 0;
   out_1350370038110704908[38] = 0;
   out_1350370038110704908[39] = 0;
   out_1350370038110704908[40] = 0;
   out_1350370038110704908[41] = 0;
   out_1350370038110704908[42] = 0;
   out_1350370038110704908[43] = 0;
   out_1350370038110704908[44] = 1;
   out_1350370038110704908[45] = 0;
   out_1350370038110704908[46] = 0;
   out_1350370038110704908[47] = 1;
   out_1350370038110704908[48] = 0;
   out_1350370038110704908[49] = 0;
   out_1350370038110704908[50] = 0;
   out_1350370038110704908[51] = 0;
   out_1350370038110704908[52] = 0;
   out_1350370038110704908[53] = 0;
}
void h_10(double *state, double *unused, double *out_2778792854689615805) {
   out_2778792854689615805[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2778792854689615805[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2778792854689615805[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_6975695228676110858) {
   out_6975695228676110858[0] = 0;
   out_6975695228676110858[1] = 9.8100000000000005*cos(state[1]);
   out_6975695228676110858[2] = 0;
   out_6975695228676110858[3] = 0;
   out_6975695228676110858[4] = -state[8];
   out_6975695228676110858[5] = state[7];
   out_6975695228676110858[6] = 0;
   out_6975695228676110858[7] = state[5];
   out_6975695228676110858[8] = -state[4];
   out_6975695228676110858[9] = 0;
   out_6975695228676110858[10] = 0;
   out_6975695228676110858[11] = 0;
   out_6975695228676110858[12] = 1;
   out_6975695228676110858[13] = 0;
   out_6975695228676110858[14] = 0;
   out_6975695228676110858[15] = 1;
   out_6975695228676110858[16] = 0;
   out_6975695228676110858[17] = 0;
   out_6975695228676110858[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_6975695228676110858[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_6975695228676110858[20] = 0;
   out_6975695228676110858[21] = state[8];
   out_6975695228676110858[22] = 0;
   out_6975695228676110858[23] = -state[6];
   out_6975695228676110858[24] = -state[5];
   out_6975695228676110858[25] = 0;
   out_6975695228676110858[26] = state[3];
   out_6975695228676110858[27] = 0;
   out_6975695228676110858[28] = 0;
   out_6975695228676110858[29] = 0;
   out_6975695228676110858[30] = 0;
   out_6975695228676110858[31] = 1;
   out_6975695228676110858[32] = 0;
   out_6975695228676110858[33] = 0;
   out_6975695228676110858[34] = 1;
   out_6975695228676110858[35] = 0;
   out_6975695228676110858[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_6975695228676110858[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_6975695228676110858[38] = 0;
   out_6975695228676110858[39] = -state[7];
   out_6975695228676110858[40] = state[6];
   out_6975695228676110858[41] = 0;
   out_6975695228676110858[42] = state[4];
   out_6975695228676110858[43] = -state[3];
   out_6975695228676110858[44] = 0;
   out_6975695228676110858[45] = 0;
   out_6975695228676110858[46] = 0;
   out_6975695228676110858[47] = 0;
   out_6975695228676110858[48] = 0;
   out_6975695228676110858[49] = 0;
   out_6975695228676110858[50] = 1;
   out_6975695228676110858[51] = 0;
   out_6975695228676110858[52] = 0;
   out_6975695228676110858[53] = 1;
}
void h_13(double *state, double *unused, double *out_6065858765044934323) {
   out_6065858765044934323[0] = state[3];
   out_6065858765044934323[1] = state[4];
   out_6065858765044934323[2] = state[5];
}
void H_13(double *state, double *unused, double *out_4562643863443037709) {
   out_4562643863443037709[0] = 0;
   out_4562643863443037709[1] = 0;
   out_4562643863443037709[2] = 0;
   out_4562643863443037709[3] = 1;
   out_4562643863443037709[4] = 0;
   out_4562643863443037709[5] = 0;
   out_4562643863443037709[6] = 0;
   out_4562643863443037709[7] = 0;
   out_4562643863443037709[8] = 0;
   out_4562643863443037709[9] = 0;
   out_4562643863443037709[10] = 0;
   out_4562643863443037709[11] = 0;
   out_4562643863443037709[12] = 0;
   out_4562643863443037709[13] = 0;
   out_4562643863443037709[14] = 0;
   out_4562643863443037709[15] = 0;
   out_4562643863443037709[16] = 0;
   out_4562643863443037709[17] = 0;
   out_4562643863443037709[18] = 0;
   out_4562643863443037709[19] = 0;
   out_4562643863443037709[20] = 0;
   out_4562643863443037709[21] = 0;
   out_4562643863443037709[22] = 1;
   out_4562643863443037709[23] = 0;
   out_4562643863443037709[24] = 0;
   out_4562643863443037709[25] = 0;
   out_4562643863443037709[26] = 0;
   out_4562643863443037709[27] = 0;
   out_4562643863443037709[28] = 0;
   out_4562643863443037709[29] = 0;
   out_4562643863443037709[30] = 0;
   out_4562643863443037709[31] = 0;
   out_4562643863443037709[32] = 0;
   out_4562643863443037709[33] = 0;
   out_4562643863443037709[34] = 0;
   out_4562643863443037709[35] = 0;
   out_4562643863443037709[36] = 0;
   out_4562643863443037709[37] = 0;
   out_4562643863443037709[38] = 0;
   out_4562643863443037709[39] = 0;
   out_4562643863443037709[40] = 0;
   out_4562643863443037709[41] = 1;
   out_4562643863443037709[42] = 0;
   out_4562643863443037709[43] = 0;
   out_4562643863443037709[44] = 0;
   out_4562643863443037709[45] = 0;
   out_4562643863443037709[46] = 0;
   out_4562643863443037709[47] = 0;
   out_4562643863443037709[48] = 0;
   out_4562643863443037709[49] = 0;
   out_4562643863443037709[50] = 0;
   out_4562643863443037709[51] = 0;
   out_4562643863443037709[52] = 0;
   out_4562643863443037709[53] = 0;
}
void h_14(double *state, double *unused, double *out_8375431388355614667) {
   out_8375431388355614667[0] = state[6];
   out_8375431388355614667[1] = state[7];
   out_8375431388355614667[2] = state[8];
}
void H_14(double *state, double *unused, double *out_5313610894450189437) {
   out_5313610894450189437[0] = 0;
   out_5313610894450189437[1] = 0;
   out_5313610894450189437[2] = 0;
   out_5313610894450189437[3] = 0;
   out_5313610894450189437[4] = 0;
   out_5313610894450189437[5] = 0;
   out_5313610894450189437[6] = 1;
   out_5313610894450189437[7] = 0;
   out_5313610894450189437[8] = 0;
   out_5313610894450189437[9] = 0;
   out_5313610894450189437[10] = 0;
   out_5313610894450189437[11] = 0;
   out_5313610894450189437[12] = 0;
   out_5313610894450189437[13] = 0;
   out_5313610894450189437[14] = 0;
   out_5313610894450189437[15] = 0;
   out_5313610894450189437[16] = 0;
   out_5313610894450189437[17] = 0;
   out_5313610894450189437[18] = 0;
   out_5313610894450189437[19] = 0;
   out_5313610894450189437[20] = 0;
   out_5313610894450189437[21] = 0;
   out_5313610894450189437[22] = 0;
   out_5313610894450189437[23] = 0;
   out_5313610894450189437[24] = 0;
   out_5313610894450189437[25] = 1;
   out_5313610894450189437[26] = 0;
   out_5313610894450189437[27] = 0;
   out_5313610894450189437[28] = 0;
   out_5313610894450189437[29] = 0;
   out_5313610894450189437[30] = 0;
   out_5313610894450189437[31] = 0;
   out_5313610894450189437[32] = 0;
   out_5313610894450189437[33] = 0;
   out_5313610894450189437[34] = 0;
   out_5313610894450189437[35] = 0;
   out_5313610894450189437[36] = 0;
   out_5313610894450189437[37] = 0;
   out_5313610894450189437[38] = 0;
   out_5313610894450189437[39] = 0;
   out_5313610894450189437[40] = 0;
   out_5313610894450189437[41] = 0;
   out_5313610894450189437[42] = 0;
   out_5313610894450189437[43] = 0;
   out_5313610894450189437[44] = 1;
   out_5313610894450189437[45] = 0;
   out_5313610894450189437[46] = 0;
   out_5313610894450189437[47] = 0;
   out_5313610894450189437[48] = 0;
   out_5313610894450189437[49] = 0;
   out_5313610894450189437[50] = 0;
   out_5313610894450189437[51] = 0;
   out_5313610894450189437[52] = 0;
   out_5313610894450189437[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_5021990848848308478) {
  err_fun(nom_x, delta_x, out_5021990848848308478);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_5839460376867559430) {
  inv_err_fun(nom_x, true_x, out_5839460376867559430);
}
void pose_H_mod_fun(double *state, double *out_8152012369541025366) {
  H_mod_fun(state, out_8152012369541025366);
}
void pose_f_fun(double *state, double dt, double *out_8228077410939529521) {
  f_fun(state,  dt, out_8228077410939529521);
}
void pose_F_fun(double *state, double dt, double *out_1512246868147386489) {
  F_fun(state,  dt, out_1512246868147386489);
}
void pose_h_4(double *state, double *unused, double *out_5673540491165465637) {
  h_4(state, unused, out_5673540491165465637);
}
void pose_H_4(double *state, double *unused, double *out_1350370038110704908) {
  H_4(state, unused, out_1350370038110704908);
}
void pose_h_10(double *state, double *unused, double *out_2778792854689615805) {
  h_10(state, unused, out_2778792854689615805);
}
void pose_H_10(double *state, double *unused, double *out_6975695228676110858) {
  H_10(state, unused, out_6975695228676110858);
}
void pose_h_13(double *state, double *unused, double *out_6065858765044934323) {
  h_13(state, unused, out_6065858765044934323);
}
void pose_H_13(double *state, double *unused, double *out_4562643863443037709) {
  H_13(state, unused, out_4562643863443037709);
}
void pose_h_14(double *state, double *unused, double *out_8375431388355614667) {
  h_14(state, unused, out_8375431388355614667);
}
void pose_H_14(double *state, double *unused, double *out_5313610894450189437) {
  H_14(state, unused, out_5313610894450189437);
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
