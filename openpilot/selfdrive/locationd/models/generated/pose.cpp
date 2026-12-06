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
void err_fun(double *nom_x, double *delta_x, double *out_8652511647001690639) {
   out_8652511647001690639[0] = delta_x[0] + nom_x[0];
   out_8652511647001690639[1] = delta_x[1] + nom_x[1];
   out_8652511647001690639[2] = delta_x[2] + nom_x[2];
   out_8652511647001690639[3] = delta_x[3] + nom_x[3];
   out_8652511647001690639[4] = delta_x[4] + nom_x[4];
   out_8652511647001690639[5] = delta_x[5] + nom_x[5];
   out_8652511647001690639[6] = delta_x[6] + nom_x[6];
   out_8652511647001690639[7] = delta_x[7] + nom_x[7];
   out_8652511647001690639[8] = delta_x[8] + nom_x[8];
   out_8652511647001690639[9] = delta_x[9] + nom_x[9];
   out_8652511647001690639[10] = delta_x[10] + nom_x[10];
   out_8652511647001690639[11] = delta_x[11] + nom_x[11];
   out_8652511647001690639[12] = delta_x[12] + nom_x[12];
   out_8652511647001690639[13] = delta_x[13] + nom_x[13];
   out_8652511647001690639[14] = delta_x[14] + nom_x[14];
   out_8652511647001690639[15] = delta_x[15] + nom_x[15];
   out_8652511647001690639[16] = delta_x[16] + nom_x[16];
   out_8652511647001690639[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_6598502970573123164) {
   out_6598502970573123164[0] = -nom_x[0] + true_x[0];
   out_6598502970573123164[1] = -nom_x[1] + true_x[1];
   out_6598502970573123164[2] = -nom_x[2] + true_x[2];
   out_6598502970573123164[3] = -nom_x[3] + true_x[3];
   out_6598502970573123164[4] = -nom_x[4] + true_x[4];
   out_6598502970573123164[5] = -nom_x[5] + true_x[5];
   out_6598502970573123164[6] = -nom_x[6] + true_x[6];
   out_6598502970573123164[7] = -nom_x[7] + true_x[7];
   out_6598502970573123164[8] = -nom_x[8] + true_x[8];
   out_6598502970573123164[9] = -nom_x[9] + true_x[9];
   out_6598502970573123164[10] = -nom_x[10] + true_x[10];
   out_6598502970573123164[11] = -nom_x[11] + true_x[11];
   out_6598502970573123164[12] = -nom_x[12] + true_x[12];
   out_6598502970573123164[13] = -nom_x[13] + true_x[13];
   out_6598502970573123164[14] = -nom_x[14] + true_x[14];
   out_6598502970573123164[15] = -nom_x[15] + true_x[15];
   out_6598502970573123164[16] = -nom_x[16] + true_x[16];
   out_6598502970573123164[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4793385695492758175) {
   out_4793385695492758175[0] = 1.0;
   out_4793385695492758175[1] = 0.0;
   out_4793385695492758175[2] = 0.0;
   out_4793385695492758175[3] = 0.0;
   out_4793385695492758175[4] = 0.0;
   out_4793385695492758175[5] = 0.0;
   out_4793385695492758175[6] = 0.0;
   out_4793385695492758175[7] = 0.0;
   out_4793385695492758175[8] = 0.0;
   out_4793385695492758175[9] = 0.0;
   out_4793385695492758175[10] = 0.0;
   out_4793385695492758175[11] = 0.0;
   out_4793385695492758175[12] = 0.0;
   out_4793385695492758175[13] = 0.0;
   out_4793385695492758175[14] = 0.0;
   out_4793385695492758175[15] = 0.0;
   out_4793385695492758175[16] = 0.0;
   out_4793385695492758175[17] = 0.0;
   out_4793385695492758175[18] = 0.0;
   out_4793385695492758175[19] = 1.0;
   out_4793385695492758175[20] = 0.0;
   out_4793385695492758175[21] = 0.0;
   out_4793385695492758175[22] = 0.0;
   out_4793385695492758175[23] = 0.0;
   out_4793385695492758175[24] = 0.0;
   out_4793385695492758175[25] = 0.0;
   out_4793385695492758175[26] = 0.0;
   out_4793385695492758175[27] = 0.0;
   out_4793385695492758175[28] = 0.0;
   out_4793385695492758175[29] = 0.0;
   out_4793385695492758175[30] = 0.0;
   out_4793385695492758175[31] = 0.0;
   out_4793385695492758175[32] = 0.0;
   out_4793385695492758175[33] = 0.0;
   out_4793385695492758175[34] = 0.0;
   out_4793385695492758175[35] = 0.0;
   out_4793385695492758175[36] = 0.0;
   out_4793385695492758175[37] = 0.0;
   out_4793385695492758175[38] = 1.0;
   out_4793385695492758175[39] = 0.0;
   out_4793385695492758175[40] = 0.0;
   out_4793385695492758175[41] = 0.0;
   out_4793385695492758175[42] = 0.0;
   out_4793385695492758175[43] = 0.0;
   out_4793385695492758175[44] = 0.0;
   out_4793385695492758175[45] = 0.0;
   out_4793385695492758175[46] = 0.0;
   out_4793385695492758175[47] = 0.0;
   out_4793385695492758175[48] = 0.0;
   out_4793385695492758175[49] = 0.0;
   out_4793385695492758175[50] = 0.0;
   out_4793385695492758175[51] = 0.0;
   out_4793385695492758175[52] = 0.0;
   out_4793385695492758175[53] = 0.0;
   out_4793385695492758175[54] = 0.0;
   out_4793385695492758175[55] = 0.0;
   out_4793385695492758175[56] = 0.0;
   out_4793385695492758175[57] = 1.0;
   out_4793385695492758175[58] = 0.0;
   out_4793385695492758175[59] = 0.0;
   out_4793385695492758175[60] = 0.0;
   out_4793385695492758175[61] = 0.0;
   out_4793385695492758175[62] = 0.0;
   out_4793385695492758175[63] = 0.0;
   out_4793385695492758175[64] = 0.0;
   out_4793385695492758175[65] = 0.0;
   out_4793385695492758175[66] = 0.0;
   out_4793385695492758175[67] = 0.0;
   out_4793385695492758175[68] = 0.0;
   out_4793385695492758175[69] = 0.0;
   out_4793385695492758175[70] = 0.0;
   out_4793385695492758175[71] = 0.0;
   out_4793385695492758175[72] = 0.0;
   out_4793385695492758175[73] = 0.0;
   out_4793385695492758175[74] = 0.0;
   out_4793385695492758175[75] = 0.0;
   out_4793385695492758175[76] = 1.0;
   out_4793385695492758175[77] = 0.0;
   out_4793385695492758175[78] = 0.0;
   out_4793385695492758175[79] = 0.0;
   out_4793385695492758175[80] = 0.0;
   out_4793385695492758175[81] = 0.0;
   out_4793385695492758175[82] = 0.0;
   out_4793385695492758175[83] = 0.0;
   out_4793385695492758175[84] = 0.0;
   out_4793385695492758175[85] = 0.0;
   out_4793385695492758175[86] = 0.0;
   out_4793385695492758175[87] = 0.0;
   out_4793385695492758175[88] = 0.0;
   out_4793385695492758175[89] = 0.0;
   out_4793385695492758175[90] = 0.0;
   out_4793385695492758175[91] = 0.0;
   out_4793385695492758175[92] = 0.0;
   out_4793385695492758175[93] = 0.0;
   out_4793385695492758175[94] = 0.0;
   out_4793385695492758175[95] = 1.0;
   out_4793385695492758175[96] = 0.0;
   out_4793385695492758175[97] = 0.0;
   out_4793385695492758175[98] = 0.0;
   out_4793385695492758175[99] = 0.0;
   out_4793385695492758175[100] = 0.0;
   out_4793385695492758175[101] = 0.0;
   out_4793385695492758175[102] = 0.0;
   out_4793385695492758175[103] = 0.0;
   out_4793385695492758175[104] = 0.0;
   out_4793385695492758175[105] = 0.0;
   out_4793385695492758175[106] = 0.0;
   out_4793385695492758175[107] = 0.0;
   out_4793385695492758175[108] = 0.0;
   out_4793385695492758175[109] = 0.0;
   out_4793385695492758175[110] = 0.0;
   out_4793385695492758175[111] = 0.0;
   out_4793385695492758175[112] = 0.0;
   out_4793385695492758175[113] = 0.0;
   out_4793385695492758175[114] = 1.0;
   out_4793385695492758175[115] = 0.0;
   out_4793385695492758175[116] = 0.0;
   out_4793385695492758175[117] = 0.0;
   out_4793385695492758175[118] = 0.0;
   out_4793385695492758175[119] = 0.0;
   out_4793385695492758175[120] = 0.0;
   out_4793385695492758175[121] = 0.0;
   out_4793385695492758175[122] = 0.0;
   out_4793385695492758175[123] = 0.0;
   out_4793385695492758175[124] = 0.0;
   out_4793385695492758175[125] = 0.0;
   out_4793385695492758175[126] = 0.0;
   out_4793385695492758175[127] = 0.0;
   out_4793385695492758175[128] = 0.0;
   out_4793385695492758175[129] = 0.0;
   out_4793385695492758175[130] = 0.0;
   out_4793385695492758175[131] = 0.0;
   out_4793385695492758175[132] = 0.0;
   out_4793385695492758175[133] = 1.0;
   out_4793385695492758175[134] = 0.0;
   out_4793385695492758175[135] = 0.0;
   out_4793385695492758175[136] = 0.0;
   out_4793385695492758175[137] = 0.0;
   out_4793385695492758175[138] = 0.0;
   out_4793385695492758175[139] = 0.0;
   out_4793385695492758175[140] = 0.0;
   out_4793385695492758175[141] = 0.0;
   out_4793385695492758175[142] = 0.0;
   out_4793385695492758175[143] = 0.0;
   out_4793385695492758175[144] = 0.0;
   out_4793385695492758175[145] = 0.0;
   out_4793385695492758175[146] = 0.0;
   out_4793385695492758175[147] = 0.0;
   out_4793385695492758175[148] = 0.0;
   out_4793385695492758175[149] = 0.0;
   out_4793385695492758175[150] = 0.0;
   out_4793385695492758175[151] = 0.0;
   out_4793385695492758175[152] = 1.0;
   out_4793385695492758175[153] = 0.0;
   out_4793385695492758175[154] = 0.0;
   out_4793385695492758175[155] = 0.0;
   out_4793385695492758175[156] = 0.0;
   out_4793385695492758175[157] = 0.0;
   out_4793385695492758175[158] = 0.0;
   out_4793385695492758175[159] = 0.0;
   out_4793385695492758175[160] = 0.0;
   out_4793385695492758175[161] = 0.0;
   out_4793385695492758175[162] = 0.0;
   out_4793385695492758175[163] = 0.0;
   out_4793385695492758175[164] = 0.0;
   out_4793385695492758175[165] = 0.0;
   out_4793385695492758175[166] = 0.0;
   out_4793385695492758175[167] = 0.0;
   out_4793385695492758175[168] = 0.0;
   out_4793385695492758175[169] = 0.0;
   out_4793385695492758175[170] = 0.0;
   out_4793385695492758175[171] = 1.0;
   out_4793385695492758175[172] = 0.0;
   out_4793385695492758175[173] = 0.0;
   out_4793385695492758175[174] = 0.0;
   out_4793385695492758175[175] = 0.0;
   out_4793385695492758175[176] = 0.0;
   out_4793385695492758175[177] = 0.0;
   out_4793385695492758175[178] = 0.0;
   out_4793385695492758175[179] = 0.0;
   out_4793385695492758175[180] = 0.0;
   out_4793385695492758175[181] = 0.0;
   out_4793385695492758175[182] = 0.0;
   out_4793385695492758175[183] = 0.0;
   out_4793385695492758175[184] = 0.0;
   out_4793385695492758175[185] = 0.0;
   out_4793385695492758175[186] = 0.0;
   out_4793385695492758175[187] = 0.0;
   out_4793385695492758175[188] = 0.0;
   out_4793385695492758175[189] = 0.0;
   out_4793385695492758175[190] = 1.0;
   out_4793385695492758175[191] = 0.0;
   out_4793385695492758175[192] = 0.0;
   out_4793385695492758175[193] = 0.0;
   out_4793385695492758175[194] = 0.0;
   out_4793385695492758175[195] = 0.0;
   out_4793385695492758175[196] = 0.0;
   out_4793385695492758175[197] = 0.0;
   out_4793385695492758175[198] = 0.0;
   out_4793385695492758175[199] = 0.0;
   out_4793385695492758175[200] = 0.0;
   out_4793385695492758175[201] = 0.0;
   out_4793385695492758175[202] = 0.0;
   out_4793385695492758175[203] = 0.0;
   out_4793385695492758175[204] = 0.0;
   out_4793385695492758175[205] = 0.0;
   out_4793385695492758175[206] = 0.0;
   out_4793385695492758175[207] = 0.0;
   out_4793385695492758175[208] = 0.0;
   out_4793385695492758175[209] = 1.0;
   out_4793385695492758175[210] = 0.0;
   out_4793385695492758175[211] = 0.0;
   out_4793385695492758175[212] = 0.0;
   out_4793385695492758175[213] = 0.0;
   out_4793385695492758175[214] = 0.0;
   out_4793385695492758175[215] = 0.0;
   out_4793385695492758175[216] = 0.0;
   out_4793385695492758175[217] = 0.0;
   out_4793385695492758175[218] = 0.0;
   out_4793385695492758175[219] = 0.0;
   out_4793385695492758175[220] = 0.0;
   out_4793385695492758175[221] = 0.0;
   out_4793385695492758175[222] = 0.0;
   out_4793385695492758175[223] = 0.0;
   out_4793385695492758175[224] = 0.0;
   out_4793385695492758175[225] = 0.0;
   out_4793385695492758175[226] = 0.0;
   out_4793385695492758175[227] = 0.0;
   out_4793385695492758175[228] = 1.0;
   out_4793385695492758175[229] = 0.0;
   out_4793385695492758175[230] = 0.0;
   out_4793385695492758175[231] = 0.0;
   out_4793385695492758175[232] = 0.0;
   out_4793385695492758175[233] = 0.0;
   out_4793385695492758175[234] = 0.0;
   out_4793385695492758175[235] = 0.0;
   out_4793385695492758175[236] = 0.0;
   out_4793385695492758175[237] = 0.0;
   out_4793385695492758175[238] = 0.0;
   out_4793385695492758175[239] = 0.0;
   out_4793385695492758175[240] = 0.0;
   out_4793385695492758175[241] = 0.0;
   out_4793385695492758175[242] = 0.0;
   out_4793385695492758175[243] = 0.0;
   out_4793385695492758175[244] = 0.0;
   out_4793385695492758175[245] = 0.0;
   out_4793385695492758175[246] = 0.0;
   out_4793385695492758175[247] = 1.0;
   out_4793385695492758175[248] = 0.0;
   out_4793385695492758175[249] = 0.0;
   out_4793385695492758175[250] = 0.0;
   out_4793385695492758175[251] = 0.0;
   out_4793385695492758175[252] = 0.0;
   out_4793385695492758175[253] = 0.0;
   out_4793385695492758175[254] = 0.0;
   out_4793385695492758175[255] = 0.0;
   out_4793385695492758175[256] = 0.0;
   out_4793385695492758175[257] = 0.0;
   out_4793385695492758175[258] = 0.0;
   out_4793385695492758175[259] = 0.0;
   out_4793385695492758175[260] = 0.0;
   out_4793385695492758175[261] = 0.0;
   out_4793385695492758175[262] = 0.0;
   out_4793385695492758175[263] = 0.0;
   out_4793385695492758175[264] = 0.0;
   out_4793385695492758175[265] = 0.0;
   out_4793385695492758175[266] = 1.0;
   out_4793385695492758175[267] = 0.0;
   out_4793385695492758175[268] = 0.0;
   out_4793385695492758175[269] = 0.0;
   out_4793385695492758175[270] = 0.0;
   out_4793385695492758175[271] = 0.0;
   out_4793385695492758175[272] = 0.0;
   out_4793385695492758175[273] = 0.0;
   out_4793385695492758175[274] = 0.0;
   out_4793385695492758175[275] = 0.0;
   out_4793385695492758175[276] = 0.0;
   out_4793385695492758175[277] = 0.0;
   out_4793385695492758175[278] = 0.0;
   out_4793385695492758175[279] = 0.0;
   out_4793385695492758175[280] = 0.0;
   out_4793385695492758175[281] = 0.0;
   out_4793385695492758175[282] = 0.0;
   out_4793385695492758175[283] = 0.0;
   out_4793385695492758175[284] = 0.0;
   out_4793385695492758175[285] = 1.0;
   out_4793385695492758175[286] = 0.0;
   out_4793385695492758175[287] = 0.0;
   out_4793385695492758175[288] = 0.0;
   out_4793385695492758175[289] = 0.0;
   out_4793385695492758175[290] = 0.0;
   out_4793385695492758175[291] = 0.0;
   out_4793385695492758175[292] = 0.0;
   out_4793385695492758175[293] = 0.0;
   out_4793385695492758175[294] = 0.0;
   out_4793385695492758175[295] = 0.0;
   out_4793385695492758175[296] = 0.0;
   out_4793385695492758175[297] = 0.0;
   out_4793385695492758175[298] = 0.0;
   out_4793385695492758175[299] = 0.0;
   out_4793385695492758175[300] = 0.0;
   out_4793385695492758175[301] = 0.0;
   out_4793385695492758175[302] = 0.0;
   out_4793385695492758175[303] = 0.0;
   out_4793385695492758175[304] = 1.0;
   out_4793385695492758175[305] = 0.0;
   out_4793385695492758175[306] = 0.0;
   out_4793385695492758175[307] = 0.0;
   out_4793385695492758175[308] = 0.0;
   out_4793385695492758175[309] = 0.0;
   out_4793385695492758175[310] = 0.0;
   out_4793385695492758175[311] = 0.0;
   out_4793385695492758175[312] = 0.0;
   out_4793385695492758175[313] = 0.0;
   out_4793385695492758175[314] = 0.0;
   out_4793385695492758175[315] = 0.0;
   out_4793385695492758175[316] = 0.0;
   out_4793385695492758175[317] = 0.0;
   out_4793385695492758175[318] = 0.0;
   out_4793385695492758175[319] = 0.0;
   out_4793385695492758175[320] = 0.0;
   out_4793385695492758175[321] = 0.0;
   out_4793385695492758175[322] = 0.0;
   out_4793385695492758175[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_2666217112483625122) {
   out_2666217112483625122[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_2666217112483625122[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_2666217112483625122[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_2666217112483625122[3] = dt*state[12] + state[3];
   out_2666217112483625122[4] = dt*state[13] + state[4];
   out_2666217112483625122[5] = dt*state[14] + state[5];
   out_2666217112483625122[6] = state[6];
   out_2666217112483625122[7] = state[7];
   out_2666217112483625122[8] = state[8];
   out_2666217112483625122[9] = state[9];
   out_2666217112483625122[10] = state[10];
   out_2666217112483625122[11] = state[11];
   out_2666217112483625122[12] = state[12];
   out_2666217112483625122[13] = state[13];
   out_2666217112483625122[14] = state[14];
   out_2666217112483625122[15] = state[15];
   out_2666217112483625122[16] = state[16];
   out_2666217112483625122[17] = state[17];
}
void F_fun(double *state, double dt, double *out_1704911257889253654) {
   out_1704911257889253654[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1704911257889253654[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1704911257889253654[2] = 0;
   out_1704911257889253654[3] = 0;
   out_1704911257889253654[4] = 0;
   out_1704911257889253654[5] = 0;
   out_1704911257889253654[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1704911257889253654[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1704911257889253654[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1704911257889253654[9] = 0;
   out_1704911257889253654[10] = 0;
   out_1704911257889253654[11] = 0;
   out_1704911257889253654[12] = 0;
   out_1704911257889253654[13] = 0;
   out_1704911257889253654[14] = 0;
   out_1704911257889253654[15] = 0;
   out_1704911257889253654[16] = 0;
   out_1704911257889253654[17] = 0;
   out_1704911257889253654[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1704911257889253654[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1704911257889253654[20] = 0;
   out_1704911257889253654[21] = 0;
   out_1704911257889253654[22] = 0;
   out_1704911257889253654[23] = 0;
   out_1704911257889253654[24] = 0;
   out_1704911257889253654[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1704911257889253654[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1704911257889253654[27] = 0;
   out_1704911257889253654[28] = 0;
   out_1704911257889253654[29] = 0;
   out_1704911257889253654[30] = 0;
   out_1704911257889253654[31] = 0;
   out_1704911257889253654[32] = 0;
   out_1704911257889253654[33] = 0;
   out_1704911257889253654[34] = 0;
   out_1704911257889253654[35] = 0;
   out_1704911257889253654[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1704911257889253654[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1704911257889253654[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1704911257889253654[39] = 0;
   out_1704911257889253654[40] = 0;
   out_1704911257889253654[41] = 0;
   out_1704911257889253654[42] = 0;
   out_1704911257889253654[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1704911257889253654[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1704911257889253654[45] = 0;
   out_1704911257889253654[46] = 0;
   out_1704911257889253654[47] = 0;
   out_1704911257889253654[48] = 0;
   out_1704911257889253654[49] = 0;
   out_1704911257889253654[50] = 0;
   out_1704911257889253654[51] = 0;
   out_1704911257889253654[52] = 0;
   out_1704911257889253654[53] = 0;
   out_1704911257889253654[54] = 0;
   out_1704911257889253654[55] = 0;
   out_1704911257889253654[56] = 0;
   out_1704911257889253654[57] = 1;
   out_1704911257889253654[58] = 0;
   out_1704911257889253654[59] = 0;
   out_1704911257889253654[60] = 0;
   out_1704911257889253654[61] = 0;
   out_1704911257889253654[62] = 0;
   out_1704911257889253654[63] = 0;
   out_1704911257889253654[64] = 0;
   out_1704911257889253654[65] = 0;
   out_1704911257889253654[66] = dt;
   out_1704911257889253654[67] = 0;
   out_1704911257889253654[68] = 0;
   out_1704911257889253654[69] = 0;
   out_1704911257889253654[70] = 0;
   out_1704911257889253654[71] = 0;
   out_1704911257889253654[72] = 0;
   out_1704911257889253654[73] = 0;
   out_1704911257889253654[74] = 0;
   out_1704911257889253654[75] = 0;
   out_1704911257889253654[76] = 1;
   out_1704911257889253654[77] = 0;
   out_1704911257889253654[78] = 0;
   out_1704911257889253654[79] = 0;
   out_1704911257889253654[80] = 0;
   out_1704911257889253654[81] = 0;
   out_1704911257889253654[82] = 0;
   out_1704911257889253654[83] = 0;
   out_1704911257889253654[84] = 0;
   out_1704911257889253654[85] = dt;
   out_1704911257889253654[86] = 0;
   out_1704911257889253654[87] = 0;
   out_1704911257889253654[88] = 0;
   out_1704911257889253654[89] = 0;
   out_1704911257889253654[90] = 0;
   out_1704911257889253654[91] = 0;
   out_1704911257889253654[92] = 0;
   out_1704911257889253654[93] = 0;
   out_1704911257889253654[94] = 0;
   out_1704911257889253654[95] = 1;
   out_1704911257889253654[96] = 0;
   out_1704911257889253654[97] = 0;
   out_1704911257889253654[98] = 0;
   out_1704911257889253654[99] = 0;
   out_1704911257889253654[100] = 0;
   out_1704911257889253654[101] = 0;
   out_1704911257889253654[102] = 0;
   out_1704911257889253654[103] = 0;
   out_1704911257889253654[104] = dt;
   out_1704911257889253654[105] = 0;
   out_1704911257889253654[106] = 0;
   out_1704911257889253654[107] = 0;
   out_1704911257889253654[108] = 0;
   out_1704911257889253654[109] = 0;
   out_1704911257889253654[110] = 0;
   out_1704911257889253654[111] = 0;
   out_1704911257889253654[112] = 0;
   out_1704911257889253654[113] = 0;
   out_1704911257889253654[114] = 1;
   out_1704911257889253654[115] = 0;
   out_1704911257889253654[116] = 0;
   out_1704911257889253654[117] = 0;
   out_1704911257889253654[118] = 0;
   out_1704911257889253654[119] = 0;
   out_1704911257889253654[120] = 0;
   out_1704911257889253654[121] = 0;
   out_1704911257889253654[122] = 0;
   out_1704911257889253654[123] = 0;
   out_1704911257889253654[124] = 0;
   out_1704911257889253654[125] = 0;
   out_1704911257889253654[126] = 0;
   out_1704911257889253654[127] = 0;
   out_1704911257889253654[128] = 0;
   out_1704911257889253654[129] = 0;
   out_1704911257889253654[130] = 0;
   out_1704911257889253654[131] = 0;
   out_1704911257889253654[132] = 0;
   out_1704911257889253654[133] = 1;
   out_1704911257889253654[134] = 0;
   out_1704911257889253654[135] = 0;
   out_1704911257889253654[136] = 0;
   out_1704911257889253654[137] = 0;
   out_1704911257889253654[138] = 0;
   out_1704911257889253654[139] = 0;
   out_1704911257889253654[140] = 0;
   out_1704911257889253654[141] = 0;
   out_1704911257889253654[142] = 0;
   out_1704911257889253654[143] = 0;
   out_1704911257889253654[144] = 0;
   out_1704911257889253654[145] = 0;
   out_1704911257889253654[146] = 0;
   out_1704911257889253654[147] = 0;
   out_1704911257889253654[148] = 0;
   out_1704911257889253654[149] = 0;
   out_1704911257889253654[150] = 0;
   out_1704911257889253654[151] = 0;
   out_1704911257889253654[152] = 1;
   out_1704911257889253654[153] = 0;
   out_1704911257889253654[154] = 0;
   out_1704911257889253654[155] = 0;
   out_1704911257889253654[156] = 0;
   out_1704911257889253654[157] = 0;
   out_1704911257889253654[158] = 0;
   out_1704911257889253654[159] = 0;
   out_1704911257889253654[160] = 0;
   out_1704911257889253654[161] = 0;
   out_1704911257889253654[162] = 0;
   out_1704911257889253654[163] = 0;
   out_1704911257889253654[164] = 0;
   out_1704911257889253654[165] = 0;
   out_1704911257889253654[166] = 0;
   out_1704911257889253654[167] = 0;
   out_1704911257889253654[168] = 0;
   out_1704911257889253654[169] = 0;
   out_1704911257889253654[170] = 0;
   out_1704911257889253654[171] = 1;
   out_1704911257889253654[172] = 0;
   out_1704911257889253654[173] = 0;
   out_1704911257889253654[174] = 0;
   out_1704911257889253654[175] = 0;
   out_1704911257889253654[176] = 0;
   out_1704911257889253654[177] = 0;
   out_1704911257889253654[178] = 0;
   out_1704911257889253654[179] = 0;
   out_1704911257889253654[180] = 0;
   out_1704911257889253654[181] = 0;
   out_1704911257889253654[182] = 0;
   out_1704911257889253654[183] = 0;
   out_1704911257889253654[184] = 0;
   out_1704911257889253654[185] = 0;
   out_1704911257889253654[186] = 0;
   out_1704911257889253654[187] = 0;
   out_1704911257889253654[188] = 0;
   out_1704911257889253654[189] = 0;
   out_1704911257889253654[190] = 1;
   out_1704911257889253654[191] = 0;
   out_1704911257889253654[192] = 0;
   out_1704911257889253654[193] = 0;
   out_1704911257889253654[194] = 0;
   out_1704911257889253654[195] = 0;
   out_1704911257889253654[196] = 0;
   out_1704911257889253654[197] = 0;
   out_1704911257889253654[198] = 0;
   out_1704911257889253654[199] = 0;
   out_1704911257889253654[200] = 0;
   out_1704911257889253654[201] = 0;
   out_1704911257889253654[202] = 0;
   out_1704911257889253654[203] = 0;
   out_1704911257889253654[204] = 0;
   out_1704911257889253654[205] = 0;
   out_1704911257889253654[206] = 0;
   out_1704911257889253654[207] = 0;
   out_1704911257889253654[208] = 0;
   out_1704911257889253654[209] = 1;
   out_1704911257889253654[210] = 0;
   out_1704911257889253654[211] = 0;
   out_1704911257889253654[212] = 0;
   out_1704911257889253654[213] = 0;
   out_1704911257889253654[214] = 0;
   out_1704911257889253654[215] = 0;
   out_1704911257889253654[216] = 0;
   out_1704911257889253654[217] = 0;
   out_1704911257889253654[218] = 0;
   out_1704911257889253654[219] = 0;
   out_1704911257889253654[220] = 0;
   out_1704911257889253654[221] = 0;
   out_1704911257889253654[222] = 0;
   out_1704911257889253654[223] = 0;
   out_1704911257889253654[224] = 0;
   out_1704911257889253654[225] = 0;
   out_1704911257889253654[226] = 0;
   out_1704911257889253654[227] = 0;
   out_1704911257889253654[228] = 1;
   out_1704911257889253654[229] = 0;
   out_1704911257889253654[230] = 0;
   out_1704911257889253654[231] = 0;
   out_1704911257889253654[232] = 0;
   out_1704911257889253654[233] = 0;
   out_1704911257889253654[234] = 0;
   out_1704911257889253654[235] = 0;
   out_1704911257889253654[236] = 0;
   out_1704911257889253654[237] = 0;
   out_1704911257889253654[238] = 0;
   out_1704911257889253654[239] = 0;
   out_1704911257889253654[240] = 0;
   out_1704911257889253654[241] = 0;
   out_1704911257889253654[242] = 0;
   out_1704911257889253654[243] = 0;
   out_1704911257889253654[244] = 0;
   out_1704911257889253654[245] = 0;
   out_1704911257889253654[246] = 0;
   out_1704911257889253654[247] = 1;
   out_1704911257889253654[248] = 0;
   out_1704911257889253654[249] = 0;
   out_1704911257889253654[250] = 0;
   out_1704911257889253654[251] = 0;
   out_1704911257889253654[252] = 0;
   out_1704911257889253654[253] = 0;
   out_1704911257889253654[254] = 0;
   out_1704911257889253654[255] = 0;
   out_1704911257889253654[256] = 0;
   out_1704911257889253654[257] = 0;
   out_1704911257889253654[258] = 0;
   out_1704911257889253654[259] = 0;
   out_1704911257889253654[260] = 0;
   out_1704911257889253654[261] = 0;
   out_1704911257889253654[262] = 0;
   out_1704911257889253654[263] = 0;
   out_1704911257889253654[264] = 0;
   out_1704911257889253654[265] = 0;
   out_1704911257889253654[266] = 1;
   out_1704911257889253654[267] = 0;
   out_1704911257889253654[268] = 0;
   out_1704911257889253654[269] = 0;
   out_1704911257889253654[270] = 0;
   out_1704911257889253654[271] = 0;
   out_1704911257889253654[272] = 0;
   out_1704911257889253654[273] = 0;
   out_1704911257889253654[274] = 0;
   out_1704911257889253654[275] = 0;
   out_1704911257889253654[276] = 0;
   out_1704911257889253654[277] = 0;
   out_1704911257889253654[278] = 0;
   out_1704911257889253654[279] = 0;
   out_1704911257889253654[280] = 0;
   out_1704911257889253654[281] = 0;
   out_1704911257889253654[282] = 0;
   out_1704911257889253654[283] = 0;
   out_1704911257889253654[284] = 0;
   out_1704911257889253654[285] = 1;
   out_1704911257889253654[286] = 0;
   out_1704911257889253654[287] = 0;
   out_1704911257889253654[288] = 0;
   out_1704911257889253654[289] = 0;
   out_1704911257889253654[290] = 0;
   out_1704911257889253654[291] = 0;
   out_1704911257889253654[292] = 0;
   out_1704911257889253654[293] = 0;
   out_1704911257889253654[294] = 0;
   out_1704911257889253654[295] = 0;
   out_1704911257889253654[296] = 0;
   out_1704911257889253654[297] = 0;
   out_1704911257889253654[298] = 0;
   out_1704911257889253654[299] = 0;
   out_1704911257889253654[300] = 0;
   out_1704911257889253654[301] = 0;
   out_1704911257889253654[302] = 0;
   out_1704911257889253654[303] = 0;
   out_1704911257889253654[304] = 1;
   out_1704911257889253654[305] = 0;
   out_1704911257889253654[306] = 0;
   out_1704911257889253654[307] = 0;
   out_1704911257889253654[308] = 0;
   out_1704911257889253654[309] = 0;
   out_1704911257889253654[310] = 0;
   out_1704911257889253654[311] = 0;
   out_1704911257889253654[312] = 0;
   out_1704911257889253654[313] = 0;
   out_1704911257889253654[314] = 0;
   out_1704911257889253654[315] = 0;
   out_1704911257889253654[316] = 0;
   out_1704911257889253654[317] = 0;
   out_1704911257889253654[318] = 0;
   out_1704911257889253654[319] = 0;
   out_1704911257889253654[320] = 0;
   out_1704911257889253654[321] = 0;
   out_1704911257889253654[322] = 0;
   out_1704911257889253654[323] = 1;
}
void h_4(double *state, double *unused, double *out_6653162854853882881) {
   out_6653162854853882881[0] = state[6] + state[9];
   out_6653162854853882881[1] = state[7] + state[10];
   out_6653162854853882881[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_1054696111259200546) {
   out_1054696111259200546[0] = 0;
   out_1054696111259200546[1] = 0;
   out_1054696111259200546[2] = 0;
   out_1054696111259200546[3] = 0;
   out_1054696111259200546[4] = 0;
   out_1054696111259200546[5] = 0;
   out_1054696111259200546[6] = 1;
   out_1054696111259200546[7] = 0;
   out_1054696111259200546[8] = 0;
   out_1054696111259200546[9] = 1;
   out_1054696111259200546[10] = 0;
   out_1054696111259200546[11] = 0;
   out_1054696111259200546[12] = 0;
   out_1054696111259200546[13] = 0;
   out_1054696111259200546[14] = 0;
   out_1054696111259200546[15] = 0;
   out_1054696111259200546[16] = 0;
   out_1054696111259200546[17] = 0;
   out_1054696111259200546[18] = 0;
   out_1054696111259200546[19] = 0;
   out_1054696111259200546[20] = 0;
   out_1054696111259200546[21] = 0;
   out_1054696111259200546[22] = 0;
   out_1054696111259200546[23] = 0;
   out_1054696111259200546[24] = 0;
   out_1054696111259200546[25] = 1;
   out_1054696111259200546[26] = 0;
   out_1054696111259200546[27] = 0;
   out_1054696111259200546[28] = 1;
   out_1054696111259200546[29] = 0;
   out_1054696111259200546[30] = 0;
   out_1054696111259200546[31] = 0;
   out_1054696111259200546[32] = 0;
   out_1054696111259200546[33] = 0;
   out_1054696111259200546[34] = 0;
   out_1054696111259200546[35] = 0;
   out_1054696111259200546[36] = 0;
   out_1054696111259200546[37] = 0;
   out_1054696111259200546[38] = 0;
   out_1054696111259200546[39] = 0;
   out_1054696111259200546[40] = 0;
   out_1054696111259200546[41] = 0;
   out_1054696111259200546[42] = 0;
   out_1054696111259200546[43] = 0;
   out_1054696111259200546[44] = 1;
   out_1054696111259200546[45] = 0;
   out_1054696111259200546[46] = 0;
   out_1054696111259200546[47] = 1;
   out_1054696111259200546[48] = 0;
   out_1054696111259200546[49] = 0;
   out_1054696111259200546[50] = 0;
   out_1054696111259200546[51] = 0;
   out_1054696111259200546[52] = 0;
   out_1054696111259200546[53] = 0;
}
void h_10(double *state, double *unused, double *out_7491567066424652701) {
   out_7491567066424652701[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_7491567066424652701[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_7491567066424652701[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_5436792322224977215) {
   out_5436792322224977215[0] = 0;
   out_5436792322224977215[1] = 9.8100000000000005*cos(state[1]);
   out_5436792322224977215[2] = 0;
   out_5436792322224977215[3] = 0;
   out_5436792322224977215[4] = -state[8];
   out_5436792322224977215[5] = state[7];
   out_5436792322224977215[6] = 0;
   out_5436792322224977215[7] = state[5];
   out_5436792322224977215[8] = -state[4];
   out_5436792322224977215[9] = 0;
   out_5436792322224977215[10] = 0;
   out_5436792322224977215[11] = 0;
   out_5436792322224977215[12] = 1;
   out_5436792322224977215[13] = 0;
   out_5436792322224977215[14] = 0;
   out_5436792322224977215[15] = 1;
   out_5436792322224977215[16] = 0;
   out_5436792322224977215[17] = 0;
   out_5436792322224977215[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_5436792322224977215[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_5436792322224977215[20] = 0;
   out_5436792322224977215[21] = state[8];
   out_5436792322224977215[22] = 0;
   out_5436792322224977215[23] = -state[6];
   out_5436792322224977215[24] = -state[5];
   out_5436792322224977215[25] = 0;
   out_5436792322224977215[26] = state[3];
   out_5436792322224977215[27] = 0;
   out_5436792322224977215[28] = 0;
   out_5436792322224977215[29] = 0;
   out_5436792322224977215[30] = 0;
   out_5436792322224977215[31] = 1;
   out_5436792322224977215[32] = 0;
   out_5436792322224977215[33] = 0;
   out_5436792322224977215[34] = 1;
   out_5436792322224977215[35] = 0;
   out_5436792322224977215[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_5436792322224977215[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_5436792322224977215[38] = 0;
   out_5436792322224977215[39] = -state[7];
   out_5436792322224977215[40] = state[6];
   out_5436792322224977215[41] = 0;
   out_5436792322224977215[42] = state[4];
   out_5436792322224977215[43] = -state[3];
   out_5436792322224977215[44] = 0;
   out_5436792322224977215[45] = 0;
   out_5436792322224977215[46] = 0;
   out_5436792322224977215[47] = 0;
   out_5436792322224977215[48] = 0;
   out_5436792322224977215[49] = 0;
   out_5436792322224977215[50] = 1;
   out_5436792322224977215[51] = 0;
   out_5436792322224977215[52] = 0;
   out_5436792322224977215[53] = 1;
}
void h_13(double *state, double *unused, double *out_1148628369733628082) {
   out_1148628369733628082[0] = state[3];
   out_1148628369733628082[1] = state[4];
   out_1148628369733628082[2] = state[5];
}
void H_13(double *state, double *unused, double *out_2157577714073132255) {
   out_2157577714073132255[0] = 0;
   out_2157577714073132255[1] = 0;
   out_2157577714073132255[2] = 0;
   out_2157577714073132255[3] = 1;
   out_2157577714073132255[4] = 0;
   out_2157577714073132255[5] = 0;
   out_2157577714073132255[6] = 0;
   out_2157577714073132255[7] = 0;
   out_2157577714073132255[8] = 0;
   out_2157577714073132255[9] = 0;
   out_2157577714073132255[10] = 0;
   out_2157577714073132255[11] = 0;
   out_2157577714073132255[12] = 0;
   out_2157577714073132255[13] = 0;
   out_2157577714073132255[14] = 0;
   out_2157577714073132255[15] = 0;
   out_2157577714073132255[16] = 0;
   out_2157577714073132255[17] = 0;
   out_2157577714073132255[18] = 0;
   out_2157577714073132255[19] = 0;
   out_2157577714073132255[20] = 0;
   out_2157577714073132255[21] = 0;
   out_2157577714073132255[22] = 1;
   out_2157577714073132255[23] = 0;
   out_2157577714073132255[24] = 0;
   out_2157577714073132255[25] = 0;
   out_2157577714073132255[26] = 0;
   out_2157577714073132255[27] = 0;
   out_2157577714073132255[28] = 0;
   out_2157577714073132255[29] = 0;
   out_2157577714073132255[30] = 0;
   out_2157577714073132255[31] = 0;
   out_2157577714073132255[32] = 0;
   out_2157577714073132255[33] = 0;
   out_2157577714073132255[34] = 0;
   out_2157577714073132255[35] = 0;
   out_2157577714073132255[36] = 0;
   out_2157577714073132255[37] = 0;
   out_2157577714073132255[38] = 0;
   out_2157577714073132255[39] = 0;
   out_2157577714073132255[40] = 0;
   out_2157577714073132255[41] = 1;
   out_2157577714073132255[42] = 0;
   out_2157577714073132255[43] = 0;
   out_2157577714073132255[44] = 0;
   out_2157577714073132255[45] = 0;
   out_2157577714073132255[46] = 0;
   out_2157577714073132255[47] = 0;
   out_2157577714073132255[48] = 0;
   out_2157577714073132255[49] = 0;
   out_2157577714073132255[50] = 0;
   out_2157577714073132255[51] = 0;
   out_2157577714073132255[52] = 0;
   out_2157577714073132255[53] = 0;
}
void h_14(double *state, double *unused, double *out_2355907675332712602) {
   out_2355907675332712602[0] = state[6];
   out_2355907675332712602[1] = state[7];
   out_2355907675332712602[2] = state[8];
}
void H_14(double *state, double *unused, double *out_2908544745080283983) {
   out_2908544745080283983[0] = 0;
   out_2908544745080283983[1] = 0;
   out_2908544745080283983[2] = 0;
   out_2908544745080283983[3] = 0;
   out_2908544745080283983[4] = 0;
   out_2908544745080283983[5] = 0;
   out_2908544745080283983[6] = 1;
   out_2908544745080283983[7] = 0;
   out_2908544745080283983[8] = 0;
   out_2908544745080283983[9] = 0;
   out_2908544745080283983[10] = 0;
   out_2908544745080283983[11] = 0;
   out_2908544745080283983[12] = 0;
   out_2908544745080283983[13] = 0;
   out_2908544745080283983[14] = 0;
   out_2908544745080283983[15] = 0;
   out_2908544745080283983[16] = 0;
   out_2908544745080283983[17] = 0;
   out_2908544745080283983[18] = 0;
   out_2908544745080283983[19] = 0;
   out_2908544745080283983[20] = 0;
   out_2908544745080283983[21] = 0;
   out_2908544745080283983[22] = 0;
   out_2908544745080283983[23] = 0;
   out_2908544745080283983[24] = 0;
   out_2908544745080283983[25] = 1;
   out_2908544745080283983[26] = 0;
   out_2908544745080283983[27] = 0;
   out_2908544745080283983[28] = 0;
   out_2908544745080283983[29] = 0;
   out_2908544745080283983[30] = 0;
   out_2908544745080283983[31] = 0;
   out_2908544745080283983[32] = 0;
   out_2908544745080283983[33] = 0;
   out_2908544745080283983[34] = 0;
   out_2908544745080283983[35] = 0;
   out_2908544745080283983[36] = 0;
   out_2908544745080283983[37] = 0;
   out_2908544745080283983[38] = 0;
   out_2908544745080283983[39] = 0;
   out_2908544745080283983[40] = 0;
   out_2908544745080283983[41] = 0;
   out_2908544745080283983[42] = 0;
   out_2908544745080283983[43] = 0;
   out_2908544745080283983[44] = 1;
   out_2908544745080283983[45] = 0;
   out_2908544745080283983[46] = 0;
   out_2908544745080283983[47] = 0;
   out_2908544745080283983[48] = 0;
   out_2908544745080283983[49] = 0;
   out_2908544745080283983[50] = 0;
   out_2908544745080283983[51] = 0;
   out_2908544745080283983[52] = 0;
   out_2908544745080283983[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_8652511647001690639) {
  err_fun(nom_x, delta_x, out_8652511647001690639);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_6598502970573123164) {
  inv_err_fun(nom_x, true_x, out_6598502970573123164);
}
void pose_H_mod_fun(double *state, double *out_4793385695492758175) {
  H_mod_fun(state, out_4793385695492758175);
}
void pose_f_fun(double *state, double dt, double *out_2666217112483625122) {
  f_fun(state,  dt, out_2666217112483625122);
}
void pose_F_fun(double *state, double dt, double *out_1704911257889253654) {
  F_fun(state,  dt, out_1704911257889253654);
}
void pose_h_4(double *state, double *unused, double *out_6653162854853882881) {
  h_4(state, unused, out_6653162854853882881);
}
void pose_H_4(double *state, double *unused, double *out_1054696111259200546) {
  H_4(state, unused, out_1054696111259200546);
}
void pose_h_10(double *state, double *unused, double *out_7491567066424652701) {
  h_10(state, unused, out_7491567066424652701);
}
void pose_H_10(double *state, double *unused, double *out_5436792322224977215) {
  H_10(state, unused, out_5436792322224977215);
}
void pose_h_13(double *state, double *unused, double *out_1148628369733628082) {
  h_13(state, unused, out_1148628369733628082);
}
void pose_H_13(double *state, double *unused, double *out_2157577714073132255) {
  H_13(state, unused, out_2157577714073132255);
}
void pose_h_14(double *state, double *unused, double *out_2355907675332712602) {
  h_14(state, unused, out_2355907675332712602);
}
void pose_H_14(double *state, double *unused, double *out_2908544745080283983) {
  H_14(state, unused, out_2908544745080283983);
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
