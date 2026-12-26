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
void err_fun(double *nom_x, double *delta_x, double *out_626044270978999520) {
   out_626044270978999520[0] = delta_x[0] + nom_x[0];
   out_626044270978999520[1] = delta_x[1] + nom_x[1];
   out_626044270978999520[2] = delta_x[2] + nom_x[2];
   out_626044270978999520[3] = delta_x[3] + nom_x[3];
   out_626044270978999520[4] = delta_x[4] + nom_x[4];
   out_626044270978999520[5] = delta_x[5] + nom_x[5];
   out_626044270978999520[6] = delta_x[6] + nom_x[6];
   out_626044270978999520[7] = delta_x[7] + nom_x[7];
   out_626044270978999520[8] = delta_x[8] + nom_x[8];
   out_626044270978999520[9] = delta_x[9] + nom_x[9];
   out_626044270978999520[10] = delta_x[10] + nom_x[10];
   out_626044270978999520[11] = delta_x[11] + nom_x[11];
   out_626044270978999520[12] = delta_x[12] + nom_x[12];
   out_626044270978999520[13] = delta_x[13] + nom_x[13];
   out_626044270978999520[14] = delta_x[14] + nom_x[14];
   out_626044270978999520[15] = delta_x[15] + nom_x[15];
   out_626044270978999520[16] = delta_x[16] + nom_x[16];
   out_626044270978999520[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1012761649449902437) {
   out_1012761649449902437[0] = -nom_x[0] + true_x[0];
   out_1012761649449902437[1] = -nom_x[1] + true_x[1];
   out_1012761649449902437[2] = -nom_x[2] + true_x[2];
   out_1012761649449902437[3] = -nom_x[3] + true_x[3];
   out_1012761649449902437[4] = -nom_x[4] + true_x[4];
   out_1012761649449902437[5] = -nom_x[5] + true_x[5];
   out_1012761649449902437[6] = -nom_x[6] + true_x[6];
   out_1012761649449902437[7] = -nom_x[7] + true_x[7];
   out_1012761649449902437[8] = -nom_x[8] + true_x[8];
   out_1012761649449902437[9] = -nom_x[9] + true_x[9];
   out_1012761649449902437[10] = -nom_x[10] + true_x[10];
   out_1012761649449902437[11] = -nom_x[11] + true_x[11];
   out_1012761649449902437[12] = -nom_x[12] + true_x[12];
   out_1012761649449902437[13] = -nom_x[13] + true_x[13];
   out_1012761649449902437[14] = -nom_x[14] + true_x[14];
   out_1012761649449902437[15] = -nom_x[15] + true_x[15];
   out_1012761649449902437[16] = -nom_x[16] + true_x[16];
   out_1012761649449902437[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_1596189158012909056) {
   out_1596189158012909056[0] = 1.0;
   out_1596189158012909056[1] = 0.0;
   out_1596189158012909056[2] = 0.0;
   out_1596189158012909056[3] = 0.0;
   out_1596189158012909056[4] = 0.0;
   out_1596189158012909056[5] = 0.0;
   out_1596189158012909056[6] = 0.0;
   out_1596189158012909056[7] = 0.0;
   out_1596189158012909056[8] = 0.0;
   out_1596189158012909056[9] = 0.0;
   out_1596189158012909056[10] = 0.0;
   out_1596189158012909056[11] = 0.0;
   out_1596189158012909056[12] = 0.0;
   out_1596189158012909056[13] = 0.0;
   out_1596189158012909056[14] = 0.0;
   out_1596189158012909056[15] = 0.0;
   out_1596189158012909056[16] = 0.0;
   out_1596189158012909056[17] = 0.0;
   out_1596189158012909056[18] = 0.0;
   out_1596189158012909056[19] = 1.0;
   out_1596189158012909056[20] = 0.0;
   out_1596189158012909056[21] = 0.0;
   out_1596189158012909056[22] = 0.0;
   out_1596189158012909056[23] = 0.0;
   out_1596189158012909056[24] = 0.0;
   out_1596189158012909056[25] = 0.0;
   out_1596189158012909056[26] = 0.0;
   out_1596189158012909056[27] = 0.0;
   out_1596189158012909056[28] = 0.0;
   out_1596189158012909056[29] = 0.0;
   out_1596189158012909056[30] = 0.0;
   out_1596189158012909056[31] = 0.0;
   out_1596189158012909056[32] = 0.0;
   out_1596189158012909056[33] = 0.0;
   out_1596189158012909056[34] = 0.0;
   out_1596189158012909056[35] = 0.0;
   out_1596189158012909056[36] = 0.0;
   out_1596189158012909056[37] = 0.0;
   out_1596189158012909056[38] = 1.0;
   out_1596189158012909056[39] = 0.0;
   out_1596189158012909056[40] = 0.0;
   out_1596189158012909056[41] = 0.0;
   out_1596189158012909056[42] = 0.0;
   out_1596189158012909056[43] = 0.0;
   out_1596189158012909056[44] = 0.0;
   out_1596189158012909056[45] = 0.0;
   out_1596189158012909056[46] = 0.0;
   out_1596189158012909056[47] = 0.0;
   out_1596189158012909056[48] = 0.0;
   out_1596189158012909056[49] = 0.0;
   out_1596189158012909056[50] = 0.0;
   out_1596189158012909056[51] = 0.0;
   out_1596189158012909056[52] = 0.0;
   out_1596189158012909056[53] = 0.0;
   out_1596189158012909056[54] = 0.0;
   out_1596189158012909056[55] = 0.0;
   out_1596189158012909056[56] = 0.0;
   out_1596189158012909056[57] = 1.0;
   out_1596189158012909056[58] = 0.0;
   out_1596189158012909056[59] = 0.0;
   out_1596189158012909056[60] = 0.0;
   out_1596189158012909056[61] = 0.0;
   out_1596189158012909056[62] = 0.0;
   out_1596189158012909056[63] = 0.0;
   out_1596189158012909056[64] = 0.0;
   out_1596189158012909056[65] = 0.0;
   out_1596189158012909056[66] = 0.0;
   out_1596189158012909056[67] = 0.0;
   out_1596189158012909056[68] = 0.0;
   out_1596189158012909056[69] = 0.0;
   out_1596189158012909056[70] = 0.0;
   out_1596189158012909056[71] = 0.0;
   out_1596189158012909056[72] = 0.0;
   out_1596189158012909056[73] = 0.0;
   out_1596189158012909056[74] = 0.0;
   out_1596189158012909056[75] = 0.0;
   out_1596189158012909056[76] = 1.0;
   out_1596189158012909056[77] = 0.0;
   out_1596189158012909056[78] = 0.0;
   out_1596189158012909056[79] = 0.0;
   out_1596189158012909056[80] = 0.0;
   out_1596189158012909056[81] = 0.0;
   out_1596189158012909056[82] = 0.0;
   out_1596189158012909056[83] = 0.0;
   out_1596189158012909056[84] = 0.0;
   out_1596189158012909056[85] = 0.0;
   out_1596189158012909056[86] = 0.0;
   out_1596189158012909056[87] = 0.0;
   out_1596189158012909056[88] = 0.0;
   out_1596189158012909056[89] = 0.0;
   out_1596189158012909056[90] = 0.0;
   out_1596189158012909056[91] = 0.0;
   out_1596189158012909056[92] = 0.0;
   out_1596189158012909056[93] = 0.0;
   out_1596189158012909056[94] = 0.0;
   out_1596189158012909056[95] = 1.0;
   out_1596189158012909056[96] = 0.0;
   out_1596189158012909056[97] = 0.0;
   out_1596189158012909056[98] = 0.0;
   out_1596189158012909056[99] = 0.0;
   out_1596189158012909056[100] = 0.0;
   out_1596189158012909056[101] = 0.0;
   out_1596189158012909056[102] = 0.0;
   out_1596189158012909056[103] = 0.0;
   out_1596189158012909056[104] = 0.0;
   out_1596189158012909056[105] = 0.0;
   out_1596189158012909056[106] = 0.0;
   out_1596189158012909056[107] = 0.0;
   out_1596189158012909056[108] = 0.0;
   out_1596189158012909056[109] = 0.0;
   out_1596189158012909056[110] = 0.0;
   out_1596189158012909056[111] = 0.0;
   out_1596189158012909056[112] = 0.0;
   out_1596189158012909056[113] = 0.0;
   out_1596189158012909056[114] = 1.0;
   out_1596189158012909056[115] = 0.0;
   out_1596189158012909056[116] = 0.0;
   out_1596189158012909056[117] = 0.0;
   out_1596189158012909056[118] = 0.0;
   out_1596189158012909056[119] = 0.0;
   out_1596189158012909056[120] = 0.0;
   out_1596189158012909056[121] = 0.0;
   out_1596189158012909056[122] = 0.0;
   out_1596189158012909056[123] = 0.0;
   out_1596189158012909056[124] = 0.0;
   out_1596189158012909056[125] = 0.0;
   out_1596189158012909056[126] = 0.0;
   out_1596189158012909056[127] = 0.0;
   out_1596189158012909056[128] = 0.0;
   out_1596189158012909056[129] = 0.0;
   out_1596189158012909056[130] = 0.0;
   out_1596189158012909056[131] = 0.0;
   out_1596189158012909056[132] = 0.0;
   out_1596189158012909056[133] = 1.0;
   out_1596189158012909056[134] = 0.0;
   out_1596189158012909056[135] = 0.0;
   out_1596189158012909056[136] = 0.0;
   out_1596189158012909056[137] = 0.0;
   out_1596189158012909056[138] = 0.0;
   out_1596189158012909056[139] = 0.0;
   out_1596189158012909056[140] = 0.0;
   out_1596189158012909056[141] = 0.0;
   out_1596189158012909056[142] = 0.0;
   out_1596189158012909056[143] = 0.0;
   out_1596189158012909056[144] = 0.0;
   out_1596189158012909056[145] = 0.0;
   out_1596189158012909056[146] = 0.0;
   out_1596189158012909056[147] = 0.0;
   out_1596189158012909056[148] = 0.0;
   out_1596189158012909056[149] = 0.0;
   out_1596189158012909056[150] = 0.0;
   out_1596189158012909056[151] = 0.0;
   out_1596189158012909056[152] = 1.0;
   out_1596189158012909056[153] = 0.0;
   out_1596189158012909056[154] = 0.0;
   out_1596189158012909056[155] = 0.0;
   out_1596189158012909056[156] = 0.0;
   out_1596189158012909056[157] = 0.0;
   out_1596189158012909056[158] = 0.0;
   out_1596189158012909056[159] = 0.0;
   out_1596189158012909056[160] = 0.0;
   out_1596189158012909056[161] = 0.0;
   out_1596189158012909056[162] = 0.0;
   out_1596189158012909056[163] = 0.0;
   out_1596189158012909056[164] = 0.0;
   out_1596189158012909056[165] = 0.0;
   out_1596189158012909056[166] = 0.0;
   out_1596189158012909056[167] = 0.0;
   out_1596189158012909056[168] = 0.0;
   out_1596189158012909056[169] = 0.0;
   out_1596189158012909056[170] = 0.0;
   out_1596189158012909056[171] = 1.0;
   out_1596189158012909056[172] = 0.0;
   out_1596189158012909056[173] = 0.0;
   out_1596189158012909056[174] = 0.0;
   out_1596189158012909056[175] = 0.0;
   out_1596189158012909056[176] = 0.0;
   out_1596189158012909056[177] = 0.0;
   out_1596189158012909056[178] = 0.0;
   out_1596189158012909056[179] = 0.0;
   out_1596189158012909056[180] = 0.0;
   out_1596189158012909056[181] = 0.0;
   out_1596189158012909056[182] = 0.0;
   out_1596189158012909056[183] = 0.0;
   out_1596189158012909056[184] = 0.0;
   out_1596189158012909056[185] = 0.0;
   out_1596189158012909056[186] = 0.0;
   out_1596189158012909056[187] = 0.0;
   out_1596189158012909056[188] = 0.0;
   out_1596189158012909056[189] = 0.0;
   out_1596189158012909056[190] = 1.0;
   out_1596189158012909056[191] = 0.0;
   out_1596189158012909056[192] = 0.0;
   out_1596189158012909056[193] = 0.0;
   out_1596189158012909056[194] = 0.0;
   out_1596189158012909056[195] = 0.0;
   out_1596189158012909056[196] = 0.0;
   out_1596189158012909056[197] = 0.0;
   out_1596189158012909056[198] = 0.0;
   out_1596189158012909056[199] = 0.0;
   out_1596189158012909056[200] = 0.0;
   out_1596189158012909056[201] = 0.0;
   out_1596189158012909056[202] = 0.0;
   out_1596189158012909056[203] = 0.0;
   out_1596189158012909056[204] = 0.0;
   out_1596189158012909056[205] = 0.0;
   out_1596189158012909056[206] = 0.0;
   out_1596189158012909056[207] = 0.0;
   out_1596189158012909056[208] = 0.0;
   out_1596189158012909056[209] = 1.0;
   out_1596189158012909056[210] = 0.0;
   out_1596189158012909056[211] = 0.0;
   out_1596189158012909056[212] = 0.0;
   out_1596189158012909056[213] = 0.0;
   out_1596189158012909056[214] = 0.0;
   out_1596189158012909056[215] = 0.0;
   out_1596189158012909056[216] = 0.0;
   out_1596189158012909056[217] = 0.0;
   out_1596189158012909056[218] = 0.0;
   out_1596189158012909056[219] = 0.0;
   out_1596189158012909056[220] = 0.0;
   out_1596189158012909056[221] = 0.0;
   out_1596189158012909056[222] = 0.0;
   out_1596189158012909056[223] = 0.0;
   out_1596189158012909056[224] = 0.0;
   out_1596189158012909056[225] = 0.0;
   out_1596189158012909056[226] = 0.0;
   out_1596189158012909056[227] = 0.0;
   out_1596189158012909056[228] = 1.0;
   out_1596189158012909056[229] = 0.0;
   out_1596189158012909056[230] = 0.0;
   out_1596189158012909056[231] = 0.0;
   out_1596189158012909056[232] = 0.0;
   out_1596189158012909056[233] = 0.0;
   out_1596189158012909056[234] = 0.0;
   out_1596189158012909056[235] = 0.0;
   out_1596189158012909056[236] = 0.0;
   out_1596189158012909056[237] = 0.0;
   out_1596189158012909056[238] = 0.0;
   out_1596189158012909056[239] = 0.0;
   out_1596189158012909056[240] = 0.0;
   out_1596189158012909056[241] = 0.0;
   out_1596189158012909056[242] = 0.0;
   out_1596189158012909056[243] = 0.0;
   out_1596189158012909056[244] = 0.0;
   out_1596189158012909056[245] = 0.0;
   out_1596189158012909056[246] = 0.0;
   out_1596189158012909056[247] = 1.0;
   out_1596189158012909056[248] = 0.0;
   out_1596189158012909056[249] = 0.0;
   out_1596189158012909056[250] = 0.0;
   out_1596189158012909056[251] = 0.0;
   out_1596189158012909056[252] = 0.0;
   out_1596189158012909056[253] = 0.0;
   out_1596189158012909056[254] = 0.0;
   out_1596189158012909056[255] = 0.0;
   out_1596189158012909056[256] = 0.0;
   out_1596189158012909056[257] = 0.0;
   out_1596189158012909056[258] = 0.0;
   out_1596189158012909056[259] = 0.0;
   out_1596189158012909056[260] = 0.0;
   out_1596189158012909056[261] = 0.0;
   out_1596189158012909056[262] = 0.0;
   out_1596189158012909056[263] = 0.0;
   out_1596189158012909056[264] = 0.0;
   out_1596189158012909056[265] = 0.0;
   out_1596189158012909056[266] = 1.0;
   out_1596189158012909056[267] = 0.0;
   out_1596189158012909056[268] = 0.0;
   out_1596189158012909056[269] = 0.0;
   out_1596189158012909056[270] = 0.0;
   out_1596189158012909056[271] = 0.0;
   out_1596189158012909056[272] = 0.0;
   out_1596189158012909056[273] = 0.0;
   out_1596189158012909056[274] = 0.0;
   out_1596189158012909056[275] = 0.0;
   out_1596189158012909056[276] = 0.0;
   out_1596189158012909056[277] = 0.0;
   out_1596189158012909056[278] = 0.0;
   out_1596189158012909056[279] = 0.0;
   out_1596189158012909056[280] = 0.0;
   out_1596189158012909056[281] = 0.0;
   out_1596189158012909056[282] = 0.0;
   out_1596189158012909056[283] = 0.0;
   out_1596189158012909056[284] = 0.0;
   out_1596189158012909056[285] = 1.0;
   out_1596189158012909056[286] = 0.0;
   out_1596189158012909056[287] = 0.0;
   out_1596189158012909056[288] = 0.0;
   out_1596189158012909056[289] = 0.0;
   out_1596189158012909056[290] = 0.0;
   out_1596189158012909056[291] = 0.0;
   out_1596189158012909056[292] = 0.0;
   out_1596189158012909056[293] = 0.0;
   out_1596189158012909056[294] = 0.0;
   out_1596189158012909056[295] = 0.0;
   out_1596189158012909056[296] = 0.0;
   out_1596189158012909056[297] = 0.0;
   out_1596189158012909056[298] = 0.0;
   out_1596189158012909056[299] = 0.0;
   out_1596189158012909056[300] = 0.0;
   out_1596189158012909056[301] = 0.0;
   out_1596189158012909056[302] = 0.0;
   out_1596189158012909056[303] = 0.0;
   out_1596189158012909056[304] = 1.0;
   out_1596189158012909056[305] = 0.0;
   out_1596189158012909056[306] = 0.0;
   out_1596189158012909056[307] = 0.0;
   out_1596189158012909056[308] = 0.0;
   out_1596189158012909056[309] = 0.0;
   out_1596189158012909056[310] = 0.0;
   out_1596189158012909056[311] = 0.0;
   out_1596189158012909056[312] = 0.0;
   out_1596189158012909056[313] = 0.0;
   out_1596189158012909056[314] = 0.0;
   out_1596189158012909056[315] = 0.0;
   out_1596189158012909056[316] = 0.0;
   out_1596189158012909056[317] = 0.0;
   out_1596189158012909056[318] = 0.0;
   out_1596189158012909056[319] = 0.0;
   out_1596189158012909056[320] = 0.0;
   out_1596189158012909056[321] = 0.0;
   out_1596189158012909056[322] = 0.0;
   out_1596189158012909056[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_2329735366132582086) {
   out_2329735366132582086[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_2329735366132582086[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_2329735366132582086[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_2329735366132582086[3] = dt*state[12] + state[3];
   out_2329735366132582086[4] = dt*state[13] + state[4];
   out_2329735366132582086[5] = dt*state[14] + state[5];
   out_2329735366132582086[6] = state[6];
   out_2329735366132582086[7] = state[7];
   out_2329735366132582086[8] = state[8];
   out_2329735366132582086[9] = state[9];
   out_2329735366132582086[10] = state[10];
   out_2329735366132582086[11] = state[11];
   out_2329735366132582086[12] = state[12];
   out_2329735366132582086[13] = state[13];
   out_2329735366132582086[14] = state[14];
   out_2329735366132582086[15] = state[15];
   out_2329735366132582086[16] = state[16];
   out_2329735366132582086[17] = state[17];
}
void F_fun(double *state, double dt, double *out_5602510764883370418) {
   out_5602510764883370418[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5602510764883370418[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5602510764883370418[2] = 0;
   out_5602510764883370418[3] = 0;
   out_5602510764883370418[4] = 0;
   out_5602510764883370418[5] = 0;
   out_5602510764883370418[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5602510764883370418[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5602510764883370418[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5602510764883370418[9] = 0;
   out_5602510764883370418[10] = 0;
   out_5602510764883370418[11] = 0;
   out_5602510764883370418[12] = 0;
   out_5602510764883370418[13] = 0;
   out_5602510764883370418[14] = 0;
   out_5602510764883370418[15] = 0;
   out_5602510764883370418[16] = 0;
   out_5602510764883370418[17] = 0;
   out_5602510764883370418[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5602510764883370418[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5602510764883370418[20] = 0;
   out_5602510764883370418[21] = 0;
   out_5602510764883370418[22] = 0;
   out_5602510764883370418[23] = 0;
   out_5602510764883370418[24] = 0;
   out_5602510764883370418[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5602510764883370418[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5602510764883370418[27] = 0;
   out_5602510764883370418[28] = 0;
   out_5602510764883370418[29] = 0;
   out_5602510764883370418[30] = 0;
   out_5602510764883370418[31] = 0;
   out_5602510764883370418[32] = 0;
   out_5602510764883370418[33] = 0;
   out_5602510764883370418[34] = 0;
   out_5602510764883370418[35] = 0;
   out_5602510764883370418[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5602510764883370418[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5602510764883370418[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5602510764883370418[39] = 0;
   out_5602510764883370418[40] = 0;
   out_5602510764883370418[41] = 0;
   out_5602510764883370418[42] = 0;
   out_5602510764883370418[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5602510764883370418[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5602510764883370418[45] = 0;
   out_5602510764883370418[46] = 0;
   out_5602510764883370418[47] = 0;
   out_5602510764883370418[48] = 0;
   out_5602510764883370418[49] = 0;
   out_5602510764883370418[50] = 0;
   out_5602510764883370418[51] = 0;
   out_5602510764883370418[52] = 0;
   out_5602510764883370418[53] = 0;
   out_5602510764883370418[54] = 0;
   out_5602510764883370418[55] = 0;
   out_5602510764883370418[56] = 0;
   out_5602510764883370418[57] = 1;
   out_5602510764883370418[58] = 0;
   out_5602510764883370418[59] = 0;
   out_5602510764883370418[60] = 0;
   out_5602510764883370418[61] = 0;
   out_5602510764883370418[62] = 0;
   out_5602510764883370418[63] = 0;
   out_5602510764883370418[64] = 0;
   out_5602510764883370418[65] = 0;
   out_5602510764883370418[66] = dt;
   out_5602510764883370418[67] = 0;
   out_5602510764883370418[68] = 0;
   out_5602510764883370418[69] = 0;
   out_5602510764883370418[70] = 0;
   out_5602510764883370418[71] = 0;
   out_5602510764883370418[72] = 0;
   out_5602510764883370418[73] = 0;
   out_5602510764883370418[74] = 0;
   out_5602510764883370418[75] = 0;
   out_5602510764883370418[76] = 1;
   out_5602510764883370418[77] = 0;
   out_5602510764883370418[78] = 0;
   out_5602510764883370418[79] = 0;
   out_5602510764883370418[80] = 0;
   out_5602510764883370418[81] = 0;
   out_5602510764883370418[82] = 0;
   out_5602510764883370418[83] = 0;
   out_5602510764883370418[84] = 0;
   out_5602510764883370418[85] = dt;
   out_5602510764883370418[86] = 0;
   out_5602510764883370418[87] = 0;
   out_5602510764883370418[88] = 0;
   out_5602510764883370418[89] = 0;
   out_5602510764883370418[90] = 0;
   out_5602510764883370418[91] = 0;
   out_5602510764883370418[92] = 0;
   out_5602510764883370418[93] = 0;
   out_5602510764883370418[94] = 0;
   out_5602510764883370418[95] = 1;
   out_5602510764883370418[96] = 0;
   out_5602510764883370418[97] = 0;
   out_5602510764883370418[98] = 0;
   out_5602510764883370418[99] = 0;
   out_5602510764883370418[100] = 0;
   out_5602510764883370418[101] = 0;
   out_5602510764883370418[102] = 0;
   out_5602510764883370418[103] = 0;
   out_5602510764883370418[104] = dt;
   out_5602510764883370418[105] = 0;
   out_5602510764883370418[106] = 0;
   out_5602510764883370418[107] = 0;
   out_5602510764883370418[108] = 0;
   out_5602510764883370418[109] = 0;
   out_5602510764883370418[110] = 0;
   out_5602510764883370418[111] = 0;
   out_5602510764883370418[112] = 0;
   out_5602510764883370418[113] = 0;
   out_5602510764883370418[114] = 1;
   out_5602510764883370418[115] = 0;
   out_5602510764883370418[116] = 0;
   out_5602510764883370418[117] = 0;
   out_5602510764883370418[118] = 0;
   out_5602510764883370418[119] = 0;
   out_5602510764883370418[120] = 0;
   out_5602510764883370418[121] = 0;
   out_5602510764883370418[122] = 0;
   out_5602510764883370418[123] = 0;
   out_5602510764883370418[124] = 0;
   out_5602510764883370418[125] = 0;
   out_5602510764883370418[126] = 0;
   out_5602510764883370418[127] = 0;
   out_5602510764883370418[128] = 0;
   out_5602510764883370418[129] = 0;
   out_5602510764883370418[130] = 0;
   out_5602510764883370418[131] = 0;
   out_5602510764883370418[132] = 0;
   out_5602510764883370418[133] = 1;
   out_5602510764883370418[134] = 0;
   out_5602510764883370418[135] = 0;
   out_5602510764883370418[136] = 0;
   out_5602510764883370418[137] = 0;
   out_5602510764883370418[138] = 0;
   out_5602510764883370418[139] = 0;
   out_5602510764883370418[140] = 0;
   out_5602510764883370418[141] = 0;
   out_5602510764883370418[142] = 0;
   out_5602510764883370418[143] = 0;
   out_5602510764883370418[144] = 0;
   out_5602510764883370418[145] = 0;
   out_5602510764883370418[146] = 0;
   out_5602510764883370418[147] = 0;
   out_5602510764883370418[148] = 0;
   out_5602510764883370418[149] = 0;
   out_5602510764883370418[150] = 0;
   out_5602510764883370418[151] = 0;
   out_5602510764883370418[152] = 1;
   out_5602510764883370418[153] = 0;
   out_5602510764883370418[154] = 0;
   out_5602510764883370418[155] = 0;
   out_5602510764883370418[156] = 0;
   out_5602510764883370418[157] = 0;
   out_5602510764883370418[158] = 0;
   out_5602510764883370418[159] = 0;
   out_5602510764883370418[160] = 0;
   out_5602510764883370418[161] = 0;
   out_5602510764883370418[162] = 0;
   out_5602510764883370418[163] = 0;
   out_5602510764883370418[164] = 0;
   out_5602510764883370418[165] = 0;
   out_5602510764883370418[166] = 0;
   out_5602510764883370418[167] = 0;
   out_5602510764883370418[168] = 0;
   out_5602510764883370418[169] = 0;
   out_5602510764883370418[170] = 0;
   out_5602510764883370418[171] = 1;
   out_5602510764883370418[172] = 0;
   out_5602510764883370418[173] = 0;
   out_5602510764883370418[174] = 0;
   out_5602510764883370418[175] = 0;
   out_5602510764883370418[176] = 0;
   out_5602510764883370418[177] = 0;
   out_5602510764883370418[178] = 0;
   out_5602510764883370418[179] = 0;
   out_5602510764883370418[180] = 0;
   out_5602510764883370418[181] = 0;
   out_5602510764883370418[182] = 0;
   out_5602510764883370418[183] = 0;
   out_5602510764883370418[184] = 0;
   out_5602510764883370418[185] = 0;
   out_5602510764883370418[186] = 0;
   out_5602510764883370418[187] = 0;
   out_5602510764883370418[188] = 0;
   out_5602510764883370418[189] = 0;
   out_5602510764883370418[190] = 1;
   out_5602510764883370418[191] = 0;
   out_5602510764883370418[192] = 0;
   out_5602510764883370418[193] = 0;
   out_5602510764883370418[194] = 0;
   out_5602510764883370418[195] = 0;
   out_5602510764883370418[196] = 0;
   out_5602510764883370418[197] = 0;
   out_5602510764883370418[198] = 0;
   out_5602510764883370418[199] = 0;
   out_5602510764883370418[200] = 0;
   out_5602510764883370418[201] = 0;
   out_5602510764883370418[202] = 0;
   out_5602510764883370418[203] = 0;
   out_5602510764883370418[204] = 0;
   out_5602510764883370418[205] = 0;
   out_5602510764883370418[206] = 0;
   out_5602510764883370418[207] = 0;
   out_5602510764883370418[208] = 0;
   out_5602510764883370418[209] = 1;
   out_5602510764883370418[210] = 0;
   out_5602510764883370418[211] = 0;
   out_5602510764883370418[212] = 0;
   out_5602510764883370418[213] = 0;
   out_5602510764883370418[214] = 0;
   out_5602510764883370418[215] = 0;
   out_5602510764883370418[216] = 0;
   out_5602510764883370418[217] = 0;
   out_5602510764883370418[218] = 0;
   out_5602510764883370418[219] = 0;
   out_5602510764883370418[220] = 0;
   out_5602510764883370418[221] = 0;
   out_5602510764883370418[222] = 0;
   out_5602510764883370418[223] = 0;
   out_5602510764883370418[224] = 0;
   out_5602510764883370418[225] = 0;
   out_5602510764883370418[226] = 0;
   out_5602510764883370418[227] = 0;
   out_5602510764883370418[228] = 1;
   out_5602510764883370418[229] = 0;
   out_5602510764883370418[230] = 0;
   out_5602510764883370418[231] = 0;
   out_5602510764883370418[232] = 0;
   out_5602510764883370418[233] = 0;
   out_5602510764883370418[234] = 0;
   out_5602510764883370418[235] = 0;
   out_5602510764883370418[236] = 0;
   out_5602510764883370418[237] = 0;
   out_5602510764883370418[238] = 0;
   out_5602510764883370418[239] = 0;
   out_5602510764883370418[240] = 0;
   out_5602510764883370418[241] = 0;
   out_5602510764883370418[242] = 0;
   out_5602510764883370418[243] = 0;
   out_5602510764883370418[244] = 0;
   out_5602510764883370418[245] = 0;
   out_5602510764883370418[246] = 0;
   out_5602510764883370418[247] = 1;
   out_5602510764883370418[248] = 0;
   out_5602510764883370418[249] = 0;
   out_5602510764883370418[250] = 0;
   out_5602510764883370418[251] = 0;
   out_5602510764883370418[252] = 0;
   out_5602510764883370418[253] = 0;
   out_5602510764883370418[254] = 0;
   out_5602510764883370418[255] = 0;
   out_5602510764883370418[256] = 0;
   out_5602510764883370418[257] = 0;
   out_5602510764883370418[258] = 0;
   out_5602510764883370418[259] = 0;
   out_5602510764883370418[260] = 0;
   out_5602510764883370418[261] = 0;
   out_5602510764883370418[262] = 0;
   out_5602510764883370418[263] = 0;
   out_5602510764883370418[264] = 0;
   out_5602510764883370418[265] = 0;
   out_5602510764883370418[266] = 1;
   out_5602510764883370418[267] = 0;
   out_5602510764883370418[268] = 0;
   out_5602510764883370418[269] = 0;
   out_5602510764883370418[270] = 0;
   out_5602510764883370418[271] = 0;
   out_5602510764883370418[272] = 0;
   out_5602510764883370418[273] = 0;
   out_5602510764883370418[274] = 0;
   out_5602510764883370418[275] = 0;
   out_5602510764883370418[276] = 0;
   out_5602510764883370418[277] = 0;
   out_5602510764883370418[278] = 0;
   out_5602510764883370418[279] = 0;
   out_5602510764883370418[280] = 0;
   out_5602510764883370418[281] = 0;
   out_5602510764883370418[282] = 0;
   out_5602510764883370418[283] = 0;
   out_5602510764883370418[284] = 0;
   out_5602510764883370418[285] = 1;
   out_5602510764883370418[286] = 0;
   out_5602510764883370418[287] = 0;
   out_5602510764883370418[288] = 0;
   out_5602510764883370418[289] = 0;
   out_5602510764883370418[290] = 0;
   out_5602510764883370418[291] = 0;
   out_5602510764883370418[292] = 0;
   out_5602510764883370418[293] = 0;
   out_5602510764883370418[294] = 0;
   out_5602510764883370418[295] = 0;
   out_5602510764883370418[296] = 0;
   out_5602510764883370418[297] = 0;
   out_5602510764883370418[298] = 0;
   out_5602510764883370418[299] = 0;
   out_5602510764883370418[300] = 0;
   out_5602510764883370418[301] = 0;
   out_5602510764883370418[302] = 0;
   out_5602510764883370418[303] = 0;
   out_5602510764883370418[304] = 1;
   out_5602510764883370418[305] = 0;
   out_5602510764883370418[306] = 0;
   out_5602510764883370418[307] = 0;
   out_5602510764883370418[308] = 0;
   out_5602510764883370418[309] = 0;
   out_5602510764883370418[310] = 0;
   out_5602510764883370418[311] = 0;
   out_5602510764883370418[312] = 0;
   out_5602510764883370418[313] = 0;
   out_5602510764883370418[314] = 0;
   out_5602510764883370418[315] = 0;
   out_5602510764883370418[316] = 0;
   out_5602510764883370418[317] = 0;
   out_5602510764883370418[318] = 0;
   out_5602510764883370418[319] = 0;
   out_5602510764883370418[320] = 0;
   out_5602510764883370418[321] = 0;
   out_5602510764883370418[322] = 0;
   out_5602510764883370418[323] = 1;
}
void h_4(double *state, double *unused, double *out_2860762197335487394) {
   out_2860762197335487394[0] = state[6] + state[9];
   out_2860762197335487394[1] = state[7] + state[10];
   out_2860762197335487394[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_2794136639895807160) {
   out_2794136639895807160[0] = 0;
   out_2794136639895807160[1] = 0;
   out_2794136639895807160[2] = 0;
   out_2794136639895807160[3] = 0;
   out_2794136639895807160[4] = 0;
   out_2794136639895807160[5] = 0;
   out_2794136639895807160[6] = 1;
   out_2794136639895807160[7] = 0;
   out_2794136639895807160[8] = 0;
   out_2794136639895807160[9] = 1;
   out_2794136639895807160[10] = 0;
   out_2794136639895807160[11] = 0;
   out_2794136639895807160[12] = 0;
   out_2794136639895807160[13] = 0;
   out_2794136639895807160[14] = 0;
   out_2794136639895807160[15] = 0;
   out_2794136639895807160[16] = 0;
   out_2794136639895807160[17] = 0;
   out_2794136639895807160[18] = 0;
   out_2794136639895807160[19] = 0;
   out_2794136639895807160[20] = 0;
   out_2794136639895807160[21] = 0;
   out_2794136639895807160[22] = 0;
   out_2794136639895807160[23] = 0;
   out_2794136639895807160[24] = 0;
   out_2794136639895807160[25] = 1;
   out_2794136639895807160[26] = 0;
   out_2794136639895807160[27] = 0;
   out_2794136639895807160[28] = 1;
   out_2794136639895807160[29] = 0;
   out_2794136639895807160[30] = 0;
   out_2794136639895807160[31] = 0;
   out_2794136639895807160[32] = 0;
   out_2794136639895807160[33] = 0;
   out_2794136639895807160[34] = 0;
   out_2794136639895807160[35] = 0;
   out_2794136639895807160[36] = 0;
   out_2794136639895807160[37] = 0;
   out_2794136639895807160[38] = 0;
   out_2794136639895807160[39] = 0;
   out_2794136639895807160[40] = 0;
   out_2794136639895807160[41] = 0;
   out_2794136639895807160[42] = 0;
   out_2794136639895807160[43] = 0;
   out_2794136639895807160[44] = 1;
   out_2794136639895807160[45] = 0;
   out_2794136639895807160[46] = 0;
   out_2794136639895807160[47] = 1;
   out_2794136639895807160[48] = 0;
   out_2794136639895807160[49] = 0;
   out_2794136639895807160[50] = 0;
   out_2794136639895807160[51] = 0;
   out_2794136639895807160[52] = 0;
   out_2794136639895807160[53] = 0;
}
void h_10(double *state, double *unused, double *out_5973809242716159187) {
   out_5973809242716159187[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_5973809242716159187[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_5973809242716159187[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_5448509873725153204) {
   out_5448509873725153204[0] = 0;
   out_5448509873725153204[1] = 9.8100000000000005*cos(state[1]);
   out_5448509873725153204[2] = 0;
   out_5448509873725153204[3] = 0;
   out_5448509873725153204[4] = -state[8];
   out_5448509873725153204[5] = state[7];
   out_5448509873725153204[6] = 0;
   out_5448509873725153204[7] = state[5];
   out_5448509873725153204[8] = -state[4];
   out_5448509873725153204[9] = 0;
   out_5448509873725153204[10] = 0;
   out_5448509873725153204[11] = 0;
   out_5448509873725153204[12] = 1;
   out_5448509873725153204[13] = 0;
   out_5448509873725153204[14] = 0;
   out_5448509873725153204[15] = 1;
   out_5448509873725153204[16] = 0;
   out_5448509873725153204[17] = 0;
   out_5448509873725153204[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_5448509873725153204[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_5448509873725153204[20] = 0;
   out_5448509873725153204[21] = state[8];
   out_5448509873725153204[22] = 0;
   out_5448509873725153204[23] = -state[6];
   out_5448509873725153204[24] = -state[5];
   out_5448509873725153204[25] = 0;
   out_5448509873725153204[26] = state[3];
   out_5448509873725153204[27] = 0;
   out_5448509873725153204[28] = 0;
   out_5448509873725153204[29] = 0;
   out_5448509873725153204[30] = 0;
   out_5448509873725153204[31] = 1;
   out_5448509873725153204[32] = 0;
   out_5448509873725153204[33] = 0;
   out_5448509873725153204[34] = 1;
   out_5448509873725153204[35] = 0;
   out_5448509873725153204[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_5448509873725153204[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_5448509873725153204[38] = 0;
   out_5448509873725153204[39] = -state[7];
   out_5448509873725153204[40] = state[6];
   out_5448509873725153204[41] = 0;
   out_5448509873725153204[42] = state[4];
   out_5448509873725153204[43] = -state[3];
   out_5448509873725153204[44] = 0;
   out_5448509873725153204[45] = 0;
   out_5448509873725153204[46] = 0;
   out_5448509873725153204[47] = 0;
   out_5448509873725153204[48] = 0;
   out_5448509873725153204[49] = 0;
   out_5448509873725153204[50] = 1;
   out_5448509873725153204[51] = 0;
   out_5448509873725153204[52] = 0;
   out_5448509873725153204[53] = 1;
}
void h_13(double *state, double *unused, double *out_14679133226459862) {
   out_14679133226459862[0] = state[3];
   out_14679133226459862[1] = state[4];
   out_14679133226459862[2] = state[5];
}
void H_13(double *state, double *unused, double *out_1039618823406716864) {
   out_1039618823406716864[0] = 0;
   out_1039618823406716864[1] = 0;
   out_1039618823406716864[2] = 0;
   out_1039618823406716864[3] = 1;
   out_1039618823406716864[4] = 0;
   out_1039618823406716864[5] = 0;
   out_1039618823406716864[6] = 0;
   out_1039618823406716864[7] = 0;
   out_1039618823406716864[8] = 0;
   out_1039618823406716864[9] = 0;
   out_1039618823406716864[10] = 0;
   out_1039618823406716864[11] = 0;
   out_1039618823406716864[12] = 0;
   out_1039618823406716864[13] = 0;
   out_1039618823406716864[14] = 0;
   out_1039618823406716864[15] = 0;
   out_1039618823406716864[16] = 0;
   out_1039618823406716864[17] = 0;
   out_1039618823406716864[18] = 0;
   out_1039618823406716864[19] = 0;
   out_1039618823406716864[20] = 0;
   out_1039618823406716864[21] = 0;
   out_1039618823406716864[22] = 1;
   out_1039618823406716864[23] = 0;
   out_1039618823406716864[24] = 0;
   out_1039618823406716864[25] = 0;
   out_1039618823406716864[26] = 0;
   out_1039618823406716864[27] = 0;
   out_1039618823406716864[28] = 0;
   out_1039618823406716864[29] = 0;
   out_1039618823406716864[30] = 0;
   out_1039618823406716864[31] = 0;
   out_1039618823406716864[32] = 0;
   out_1039618823406716864[33] = 0;
   out_1039618823406716864[34] = 0;
   out_1039618823406716864[35] = 0;
   out_1039618823406716864[36] = 0;
   out_1039618823406716864[37] = 0;
   out_1039618823406716864[38] = 0;
   out_1039618823406716864[39] = 0;
   out_1039618823406716864[40] = 0;
   out_1039618823406716864[41] = 1;
   out_1039618823406716864[42] = 0;
   out_1039618823406716864[43] = 0;
   out_1039618823406716864[44] = 0;
   out_1039618823406716864[45] = 0;
   out_1039618823406716864[46] = 0;
   out_1039618823406716864[47] = 0;
   out_1039618823406716864[48] = 0;
   out_1039618823406716864[49] = 0;
   out_1039618823406716864[50] = 0;
   out_1039618823406716864[51] = 0;
   out_1039618823406716864[52] = 0;
   out_1039618823406716864[53] = 0;
}
void h_14(double *state, double *unused, double *out_2793714252408113519) {
   out_2793714252408113519[0] = state[6];
   out_2793714252408113519[1] = state[7];
   out_2793714252408113519[2] = state[8];
}
void H_14(double *state, double *unused, double *out_288651792399565136) {
   out_288651792399565136[0] = 0;
   out_288651792399565136[1] = 0;
   out_288651792399565136[2] = 0;
   out_288651792399565136[3] = 0;
   out_288651792399565136[4] = 0;
   out_288651792399565136[5] = 0;
   out_288651792399565136[6] = 1;
   out_288651792399565136[7] = 0;
   out_288651792399565136[8] = 0;
   out_288651792399565136[9] = 0;
   out_288651792399565136[10] = 0;
   out_288651792399565136[11] = 0;
   out_288651792399565136[12] = 0;
   out_288651792399565136[13] = 0;
   out_288651792399565136[14] = 0;
   out_288651792399565136[15] = 0;
   out_288651792399565136[16] = 0;
   out_288651792399565136[17] = 0;
   out_288651792399565136[18] = 0;
   out_288651792399565136[19] = 0;
   out_288651792399565136[20] = 0;
   out_288651792399565136[21] = 0;
   out_288651792399565136[22] = 0;
   out_288651792399565136[23] = 0;
   out_288651792399565136[24] = 0;
   out_288651792399565136[25] = 1;
   out_288651792399565136[26] = 0;
   out_288651792399565136[27] = 0;
   out_288651792399565136[28] = 0;
   out_288651792399565136[29] = 0;
   out_288651792399565136[30] = 0;
   out_288651792399565136[31] = 0;
   out_288651792399565136[32] = 0;
   out_288651792399565136[33] = 0;
   out_288651792399565136[34] = 0;
   out_288651792399565136[35] = 0;
   out_288651792399565136[36] = 0;
   out_288651792399565136[37] = 0;
   out_288651792399565136[38] = 0;
   out_288651792399565136[39] = 0;
   out_288651792399565136[40] = 0;
   out_288651792399565136[41] = 0;
   out_288651792399565136[42] = 0;
   out_288651792399565136[43] = 0;
   out_288651792399565136[44] = 1;
   out_288651792399565136[45] = 0;
   out_288651792399565136[46] = 0;
   out_288651792399565136[47] = 0;
   out_288651792399565136[48] = 0;
   out_288651792399565136[49] = 0;
   out_288651792399565136[50] = 0;
   out_288651792399565136[51] = 0;
   out_288651792399565136[52] = 0;
   out_288651792399565136[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_626044270978999520) {
  err_fun(nom_x, delta_x, out_626044270978999520);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1012761649449902437) {
  inv_err_fun(nom_x, true_x, out_1012761649449902437);
}
void pose_H_mod_fun(double *state, double *out_1596189158012909056) {
  H_mod_fun(state, out_1596189158012909056);
}
void pose_f_fun(double *state, double dt, double *out_2329735366132582086) {
  f_fun(state,  dt, out_2329735366132582086);
}
void pose_F_fun(double *state, double dt, double *out_5602510764883370418) {
  F_fun(state,  dt, out_5602510764883370418);
}
void pose_h_4(double *state, double *unused, double *out_2860762197335487394) {
  h_4(state, unused, out_2860762197335487394);
}
void pose_H_4(double *state, double *unused, double *out_2794136639895807160) {
  H_4(state, unused, out_2794136639895807160);
}
void pose_h_10(double *state, double *unused, double *out_5973809242716159187) {
  h_10(state, unused, out_5973809242716159187);
}
void pose_H_10(double *state, double *unused, double *out_5448509873725153204) {
  H_10(state, unused, out_5448509873725153204);
}
void pose_h_13(double *state, double *unused, double *out_14679133226459862) {
  h_13(state, unused, out_14679133226459862);
}
void pose_H_13(double *state, double *unused, double *out_1039618823406716864) {
  H_13(state, unused, out_1039618823406716864);
}
void pose_h_14(double *state, double *unused, double *out_2793714252408113519) {
  h_14(state, unused, out_2793714252408113519);
}
void pose_H_14(double *state, double *unused, double *out_288651792399565136) {
  H_14(state, unused, out_288651792399565136);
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
