// The matrix unit of libtpuv6e.so against a formula: an array of 2 x LANES columns, an operand of two registers, words
// of a single, two bfloat16 rows, four int8 or four E4M3, weights staged half the depth at a time, results popped half
// at a time. Usage: mxu [arrays | arrays-add | arrays-add-int8 | int8 | e4m3 | e5m2 | mxfp4 | what the model refuses]; arrays and
// arrays-add: tpu_mxu_units: 2; int8: words
// of four int8 rows, popped as int32; e4m3, e5m2: words of four 8-bit float rows, E5M2 named by rd[4].
#include "common.h"

// sf.vc.iv 0, 1 and 2 and sf.vc.v.i 2: the encodings the matrix unit has. The number is the instruction's field.
// The _a1 and _a2 kernels name array 1 or 2 in the field the encodings leave free (sf.vc.iv's rd, sf.vc.v.i's rs2).
kernel_with k_mxu_matmul_32, k_mxu_push_32, k_mxu_prep_32, k_mxu_pop_32, k_mxu_push_16;
kernel_with k_mxu_matmul_32_a1, k_mxu_push_32_a1, k_mxu_prep_32_a1, k_mxu_pop_32_a1, k_mxu_matmul_32_a2;
kernel_with k_mxu_matmul_32_e5m2, k_mxu_push_32_e5m2, k_mxu_prep_32_e5m2;
kernel_with k_mxu_scale_mx, k_mxu_matmul_mx, k_mxu_push_mx, k_mxu_prep_mx;
// The array the helpers below work on: its kernels, and the weights it holds as this program models them.
static unsigned array_on;
static kernel_with *const matmuls[] = {k_mxu_matmul_32, k_mxu_matmul_32_a1, k_mxu_matmul_32_e5m2};
static kernel_with *const pushes[] = {k_mxu_push_32, k_mxu_push_32_a1, k_mxu_push_32_e5m2};
static kernel_with *const preps[] = {k_mxu_prep_32, k_mxu_prep_32_a1, k_mxu_prep_32_e5m2};
static kernel_with *const pops[] = {k_mxu_pop_32, k_mxu_pop_32_a1, k_mxu_pop_32};
#define k_vmatmul (matmuls[array_on])
#define k_vmatpush (pushes[array_on])
#define k_vmatprep (preps[array_on])
#define k_vpop (pops[array_on])

#define IN 0ul
#define SCALE_IN 2048ul
#define OUT 4096ul
#define WIDTH (2 * LANES)
#define SLAB 2u
enum { SINGLE = 0, INT8 = 1, E4M3 = 2, BF16 = 3, E5M2 = 6, INPUTS = 4, UPPER = 4, LATCH = 4, PUSH1 = 8, PUSH2 = 16,
       ADDED = 8 };

// A float that a bfloat16 holds, of exponent 2^-30 to 2^30: every product of two is exact.
static float value(void) {
  const uint32_t bits = (random32() & 0x8000u) << 16 | (97 + random_below(61)) << 23 | (random32() & 0x7fu) << 16;
  float made;
  memcpy(&made, &bits, sizeof made);
  return made;
}
static uint32_t bits_of(float made) {
  uint32_t bits;
  memcpy(&bits, &made, sizeof bits);
  return bits;
}
// The E4M3 of a normal single whose value E4M3 holds exactly (bias 7, three bits of fraction); zero as zero.
static uint8_t e4m3_of(uint32_t bits) {
  if ((bits & 0x7fffffff) == 0) return (uint8_t)(bits >> 24 & 0x80);
  const int exponent = (int)((bits >> 23) & 0xff) - 127 + 7;
  return (uint8_t)((bits >> 24 & 0x80) | exponent << 3 | (bits >> 20 & 0x7));
}
// The E5M2 of a normal single whose value E5M2 holds exactly (bias 15, two bits of fraction); zero as zero.
static uint8_t e5m2_of(uint32_t bits) {
  if ((bits & 0x7fffffff) == 0) return (uint8_t)(bits >> 24 & 0x80);
  const int exponent = (int)((bits >> 23) & 0xff) - 127 + 15;
  return (uint8_t)((bits >> 24 & 0x80) | exponent << 2 | (bits >> 21 & 0x3));
}
// Rows of `format` in one word; E5M2 is format 2 in the field, set apart only in rd.
static unsigned pack_of(unsigned format) { return format == SINGLE ? 1 : format == BF16 ? 2 : 4; }
// `rows` rows of the columns from `first`, a column per lane, as the words of `format`.
static void place(float (*matrix)[WIDTH], unsigned rows, unsigned first, unsigned format) {
  for (unsigned lane = 0; lane < LANES; lane++)
    for (unsigned row = 0; row < rows; row++) {
      const uint32_t bits = bits_of(matrix[row][first + lane]);
      if (format == SINGLE) *(uint32_t *)spad(lane, IN + 4 * row) = bits;
      else if (format == INT8) *(int8_t *)spad(lane, IN + row) = (int8_t)matrix[row][first + lane];
      else if (format == E4M3) *(uint8_t *)spad(lane, IN + row) = e4m3_of(bits);
      else if (format == E5M2) *(uint8_t *)spad(lane, IN + row) = e5m2_of(bits);
      else *(uint16_t *)spad(lane, IN + 2 * row) = (uint16_t)(bits >> 16);
    }
}
// The upper half of an operand under a vmatprep with `prep` in its field, which the unit holds until its operand's
// next vmatpush or vmatmul.
static void prep(float (*matrix)[WIDTH], unsigned rows, unsigned format, unsigned field) {
  const unsigned long words = rows / pack_of(format);
  place(matrix, rows, LANES, format);
  if (k_vmatprep(spad(0, IN), 0, words, (format & 3) | field, 0) != words) puts("a vmatprep did not take every word");
}
// The lower half of an operand with `field` in its field, which takes the upper half held for its operand.
static void bring(kernel_with *lower, float (*matrix)[WIDTH], unsigned rows, unsigned format, unsigned field) {
  const unsigned long words = rows / pack_of(format);
  place(matrix, rows, 0, format);
  if (lower(spad(0, IN), 0, words, (format & 3) | field, 0) != words) puts("an operand did not take every word");
}
// An operand: its upper half under a vmatprep, then its lower half.
static void operand(kernel_with *lower, float (*matrix)[WIDTH], unsigned rows, unsigned format, unsigned upper,
                    unsigned field) {
  prep(matrix, rows, format, upper);
  bring(lower, matrix, rows, format, field);
}

// What each array holds, a weight at each depth of each column: the staged weights, and the active ones, which the
// last vmatmul that latched copied whole.
static float staged[3][WIDTH][WIDTH], active[3][WIDTH][WIDTH];
// `count` rows of weights to one half of the depth: what the half held moves down `count` depths, what passes its
// last is gone, and the rows take its top in their order. The other half is as it was.
static void stage(float (*rows)[WIDTH], unsigned count, unsigned half) {
  float (*top)[WIDTH] = staged[array_on] + (half == PUSH2 ? LANES : 0);
  memmove(top + count, top, (LANES - count) * sizeof *top);
  memcpy(top, rows, count * sizeof *rows);
}
static void push(float (*rows)[WIDTH], unsigned count, unsigned format, unsigned half) {
  stage(rows, count, half);
  operand(k_vmatpush, rows, count, format, 0, half);
}
// One half of the depth of a tile as the v6e pushes it, a slab at a time and the deepest first: the last slab
// pushed is at the top, and the half holds the tile's rows as they are.
static void push_half(float (*tile)[WIDTH], unsigned format, unsigned half) {
  for (unsigned slab = LANES / SLAB; slab-- > 0;)
    push(tile + (half == PUSH2 ? LANES : 0) + slab * SLAB, SLAB, format, half);
}
static void matmul(float (*a)[WIDTH], unsigned rows, unsigned format, unsigned latch) {
  if (latch) memcpy(active[array_on], staged[array_on], sizeof active[0]);
  operand(k_vmatmul, a, rows, format, INPUTS, latch);
}
// `rows` rows of the result, the lower half of the columns and then the upper, against a x the active weights: singles,
// or of int8 inputs int32, which a vpop of format 1 writes.
static unsigned checked;
static unsigned check_as(float (*a)[WIDTH], unsigned from, unsigned rows, unsigned format) {
  unsigned wrong = 0;
  for (unsigned half = 0; half < 2; half++) {
    if (k_vpop(0, spad(0, OUT), rows, (format == INT8 ? INT8 : 0) | (half ? UPPER : 0), 0) != rows)
      puts("a vpop did not take every row");
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned row = 0; row < rows; row++) {
        if (format == INT8) {
          int32_t want = 0;
          for (unsigned k = 0; k < WIDTH; k++)
            want += (int32_t)a[from + row][k] * (int32_t)active[array_on][k][half * LANES + lane];
          const int32_t got = *(int32_t *)spad(lane, OUT + 4 * row);
          if (got != want) {
            if (!wrong) printf("row %u column %u: got %d, want %d\n", from + row, half * LANES + lane, (int)got, (int)want);
            wrong++;
          }
          continue;
        }
        float want = 0;
        for (unsigned k = 0; k < WIDTH; k++) want += a[from + row][k] * active[array_on][k][half * LANES + lane];
        const float got = *(float *)spad(lane, OUT + 4 * row);
        if (memcmp(&got, &want, sizeof got)) {
          if (!wrong) printf("row %u column %u: got %g, want %g\n", from + row, half * LANES + lane, (double)got, (double)want);
          wrong++;
        }
      }
  }
  checked += 2 * LANES * rows;
  return wrong;
}
static unsigned check(float (*a)[WIDTH], unsigned from, unsigned rows) { return check_as(a, from, rows, SINGLE); }

static int refused(const char *which) {
  static float one[2][WIDTH];
  if (!strcmp(which, "pop")) {              // a vpop of what was never computed
    k_vpop(0, spad(0, OUT), 1, UPPER, 0);
  } else if (!strcmp(which, "matmul")) {    // a vmatmul with no vmatprep before it
    k_vmatmul(spad(0, IN), 0, 1, SINGLE, 0);
  } else if (!strcmp(which, "push")) {      // a vmatpush after the vmatprep of an input
    k_vmatprep(spad(0, IN), 0, 1, SINGLE | INPUTS, 0);
    k_vmatpush(spad(0, IN), 0, 1, SINGLE | PUSH1, 0);
  } else if (!strcmp(which, "rows")) {      // two words under the vmatprep, one under the vmatpush
    k_vmatprep(spad(0, IN), 0, 2, SINGLE, 0);
    k_vmatpush(spad(0, IN), 0, 1, SINGLE | PUSH1, 0);
  } else if (!strcmp(which, "weights")) {   // a vmatmul that latches before any weight
    operand(k_vmatmul, one, 2, BF16, INPUTS, LATCH);
  } else if (!strcmp(which, "latch")) {     // weights pushed, and no vmatmul has latched them
    operand(k_vmatpush, one, 2, BF16, 0, PUSH1);
    operand(k_vmatmul, one, 2, BF16, INPUTS, 0);
  } else if (!strcmp(which, "depth")) {     // a vmatpush whose field names no half of the depth
    operand(k_vmatpush, one, 2, BF16, 0, 0);
  } else if (!strcmp(which, "push3")) {     // both bits of [4:3]: the v6e's vmatpush3
    operand(k_vmatpush, one, 2, BF16, 0, PUSH1 | PUSH2);
  } else if (!strcmp(which, "prep-weights")) {  // a vmatprep of weights while one is held, untaken
    prep(one, 2, BF16, 0);
    prep(one, 2, BF16, INPUTS);
    prep(one, 2, BF16, 0);
  } else if (!strcmp(which, "prep-inputs")) {   // a vmatprep of inputs while one is held, untaken
    prep(one, 2, BF16, INPUTS);
    operand(k_vmatpush, one, 2, BF16, 0, PUSH1);
    prep(one, 2, BF16, INPUTS);
  } else if (!strcmp(which, "e5m2-format")) {  // rd[4] on a word of singles
    k_mxu_prep_32_e5m2(spad(0, IN), 0, 1, SINGLE, 0);
  } else if (!strcmp(which, "pop-singles")) {  // int8 rows popped as singles
    operand(k_vmatpush, one, 4, INT8, 0, PUSH1);
    operand(k_vmatmul, one, 4, INT8, INPUTS, LATCH);
    k_vpop(0, spad(0, OUT), 1, 0, 0);
  } else if (!strcmp(which, "pop-int32")) {    // bfloat16 rows popped as int32
    operand(k_vmatpush, one, 2, BF16, 0, PUSH1);
    operand(k_vmatmul, one, 2, BF16, INPUTS, LATCH);
    k_vpop(0, spad(0, OUT), 1, INT8, 0);
  } else if (!strcmp(which, "pop-format")) {   // a vpop of format 2: a result is a single or an int32
    k_vpop(0, spad(0, OUT), 1, E4M3, 0);
  } else if (!strcmp(which, "int8-weights")) { // int8 inputs latching bfloat16 weights
    operand(k_vmatpush, one, 2, BF16, 0, PUSH1);
    operand(k_vmatmul, one, 4, INT8, INPUTS, LATCH);
  } else if (!strcmp(which, "held-kind")) {    // an int8 upper half held, an E4M3 lower half taking it
    prep(one, 4, INT8, INPUTS);
    bring(k_vmatmul, one, 4, E4M3, 0);
  } else if (!strcmp(which, "words")) {     // elements of 16 bits
    k_mxu_push_16(spad(0, IN), 0, 1, SINGLE, 0);
  } else if (!strcmp(which, "pop-array")) { // a vpop of array 1 on a machine of one array
    k_mxu_pop_32_a1(0, spad(0, OUT), 1, 0, 0);
  } else if (!strcmp(which, "pop-add")) {   // a vpop adding array 1's rows on a machine of one array
    k_vpop(0, spad(0, OUT), 1, ADDED, 0);
  } else if (!strcmp(which, "array")) {     // a vmatmul for array 2 on a machine of two
    k_mxu_matmul_32_a2(spad(0, IN), 0, 1, SINGLE, 0);
  } else if (!strcmp(which, "mx-vl")) {     // MXFP4 block with vl != 4 or 8
    k_mxu_prep_mx(spad(0, IN), 0, 2, 0, 0);
  } else if (!strcmp(which, "mx-push")) {   // vmatpush_mx without vmatprep_mx
    k_mxu_push_mx(spad(0, IN), 0, 4, 0, 0);
  } else if (!strcmp(which, "mx-latch")) {  // vmatmul_mx LATCH=0 before any latch
    k_mxu_matmul_mx(spad(0, IN), 0, 4, 0, 0);
  } else if (!strcmp(which, "mx-rd4")) {    // vmatpush_mx with reserved rd[4] set
    k_mxu_push_mx(spad(0, IN), 0, 4, 16, 0);
  }
  puts("it ran");
  return 0;
}

// On a machine of two arrays: each its own tile, pushed by turns a slab at a time, so that what one array holds
// under a vmatprep the other does not take; both inputs' upper halves held before either vmatmul; and array 1's
// results popped before array 0's.
static int arrays(void) {
  enum { M = 8 };
  static float a[M][WIDTH], b[2][WIDTH][WIDTH];
  unsigned wrong = 0;
  for (unsigned row = 0; row < M; row++)
    for (unsigned k = 0; k < WIDTH; k++) a[row][k] = value();
  for (unsigned tile = 0; tile < 2; tile++)
    for (unsigned k = 0; k < WIDTH; k++)
      for (unsigned column = 0; column < WIDTH; column++) b[tile][k][column] = value();
  for (unsigned half = PUSH1; half <= PUSH2; half += PUSH1)
    for (unsigned at = LANES / SLAB; at-- > 0;) {
      float (*slab[2])[WIDTH];
      for (array_on = 0; array_on < 2; array_on++) {
        slab[array_on] = b[array_on] + (half == PUSH2 ? LANES : 0) + at * SLAB;
        prep(slab[array_on], SLAB, BF16, 0);           // both arrays' upper halves held, then taken the other way round
      }
      for (array_on = 2; array_on-- > 0;) {
        stage(slab[array_on], SLAB, half);
        bring(k_vmatpush, slab[array_on], SLAB, BF16, half);
      }
    }
  for (array_on = 0; array_on < 2; array_on++) prep(a, M, BF16, INPUTS);
  for (array_on = 0; array_on < 2; array_on++) {
    memcpy(active[array_on], staged[array_on], sizeof active[0]);
    bring(k_vmatmul, a, M, BF16, LATCH);
  }
  for (array_on = 2; array_on-- > 0;) wrong += check(a, 0, M);
  // The next input to array 1 alone, between pushes of a new slab to array 0 that it does not latch.
  array_on = 0;
  push(b[1] + LANES - SLAB, SLAB, BF16, PUSH1);
  array_on = 1;
  matmul(a + 2, 4, BF16, 0);
  wrong += check(a, 2, 4);
  array_on = 0;
  matmul(a + 4, 2, BF16, LATCH);
  wrong += check(a, 4, 2);
  printf("mxu arrays: %u of %u elements as the formula says\n", checked - wrong, checked);
  return wrong != 0;
}

// On a machine of two arrays, the v6e's split of K: each array its own tile and its own input, and one vpop of [3]
// from array 0 their sum, as the v6e's vpop.add of mxu0 and mxu1: bfloat16 inputs as singles, int8 as int32.
static float int8_value(void);
static int arrays_add(unsigned format) {
  enum { M = 8 };
  static float a[2][M][WIDTH], b[2][WIDTH][WIDTH];
  const unsigned rows = format == INT8 ? 4 : SLAB;
  unsigned wrong = 0;
  for (unsigned t = 0; t < 2; t++) {
    for (unsigned row = 0; row < M; row++)
      for (unsigned k = 0; k < WIDTH; k++) a[t][row][k] = format == INT8 ? int8_value() : value();
    for (unsigned k = 0; k < WIDTH; k++)
      for (unsigned column = 0; column < WIDTH; column++) b[t][k][column] = format == INT8 ? int8_value() : value();
  }
  for (array_on = 0; array_on < 2; array_on++)
    for (unsigned half = PUSH1; half <= PUSH2; half += PUSH1)
      for (unsigned at = LANES / rows; at-- > 0;) push(b[array_on] + (half == PUSH2 ? LANES : 0) + at * rows, rows, format, half);
  for (array_on = 0; array_on < 2; array_on++) matmul(a[array_on], M, format, LATCH);
  array_on = 0;
  for (unsigned half = 0; half < 2; half++) {
    if (k_vpop(0, spad(0, OUT), M, (format == INT8 ? INT8 : 0) | (half ? UPPER : 0) | ADDED, 0) != M)
      puts("a vpop did not take every row");
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned row = 0; row < M; row++, checked++) {
        const unsigned column = half * LANES + lane;
        if (format == INT8) {
          int32_t part[2] = {0, 0};
          for (unsigned t = 0; t < 2; t++)
            for (unsigned k = 0; k < WIDTH; k++) part[t] += (int32_t)a[t][row][k] * (int32_t)active[t][k][column];
          const int32_t want = part[0] + part[1], got = *(int32_t *)spad(lane, OUT + 4 * row);
          if (got != want && !wrong++) printf("row %u column %u: got %d, want %d\n", row, column, (int)got, (int)want);
          continue;
        }
        float part[2] = {0, 0};
        for (unsigned t = 0; t < 2; t++)
          for (unsigned k = 0; k < WIDTH; k++) part[t] += a[t][row][k] * active[t][k][column];
        const float want = part[0] + part[1], got = *(float *)spad(lane, OUT + 4 * row);
        if (memcmp(&got, &want, sizeof got) && !wrong++)
          printf("row %u column %u: got %g, want %g\n", row, column, (double)got, (double)want);
      }
  }
  printf("mxu arrays added (%s): %u of %u elements as the formula says\n", format == INT8 ? "int8" : "bfloat16",
         checked - wrong, checked);
  return wrong != 0;
}

// Words of four int8 rows, the v6e's four a cycle: a tile pushed four rows at a time to both halves of the depth and
// latched, an input of sixteen rows popped as int32; then a tile LANES deep, only the first half of the depth pushed
// and the input's half under the vmatprep zeros; and the next tile between vmatmuls that compute with the one before.
// Every value is an int8, extremes included.
static float int8_value(void) {
  const unsigned pick = random_below(16);
  return pick == 0 ? -128.0f : pick == 1 ? 127.0f : (float)((int)random_below(256) - 128);
}
static int int8(void) {
  enum { M = 16, ROWS = 4 };
  static float a[M][WIDTH], low[M][WIDTH], b[2][WIDTH][WIDTH];
  unsigned wrong = 0;
  for (unsigned row = 0; row < M; row++)
    for (unsigned k = 0; k < WIDTH; k++) {
      a[row][k] = int8_value();
      low[row][k] = k < LANES ? a[row][k] : 0;
    }
  for (unsigned tile = 0; tile < 2; tile++)
    for (unsigned k = 0; k < WIDTH; k++)
      for (unsigned column = 0; column < WIDTH; column++) b[tile][k][column] = int8_value();
  for (unsigned half = PUSH1; half <= PUSH2; half += PUSH1)
    for (unsigned at = LANES / ROWS; at-- > 0;) push(b[0] + (half == PUSH2 ? LANES : 0) + at * ROWS, ROWS, INT8, half);
  matmul(a, M, INT8, LATCH);
  wrong += check_as(a, 0, M / 2, INT8);
  wrong += check_as(a, M / 2, M / 2, INT8);
  for (unsigned at = LANES / ROWS; at-- > 0;) {
    push(b[1] + at * ROWS, ROWS, INT8, PUSH1);
    matmul(a + 4, ROWS, INT8, 0);
    wrong += check_as(a, 4, ROWS, INT8);
  }
  matmul(low, 8, INT8, LATCH);
  wrong += check_as(low, 0, 8, INT8);
  printf("mxu int8: %u of %u elements as the formula says\n", checked - wrong, checked);
  return wrong != 0;
}

// Words of four 8-bit float rows (E5M2 on array_on 2's kernels, rd[4]): a tile pushed four rows at a time to both
// halves of the depth, latched, and an input of sixteen rows. Every value is k/4 for |k| <= 8, which both formats
// hold, so every product and sum is exact.
static int fp8(unsigned format) {
  enum { M = 16, ROWS = 4 };
  static float a[M][WIDTH], b[WIDTH][WIDTH];
  unsigned wrong = 0;
  for (unsigned row = 0; row < M; row++)
    for (unsigned k = 0; k < WIDTH; k++) a[row][k] = ((int)random_below(17) - 8) / 4.0f;
  for (unsigned k = 0; k < WIDTH; k++)
    for (unsigned column = 0; column < WIDTH; column++) b[k][column] = ((int)random_below(17) - 8) / 4.0f;
  for (unsigned half = PUSH1; half <= PUSH2; half += PUSH1)
    for (unsigned at = LANES / ROWS; at-- > 0;) push(b + (half == PUSH2 ? LANES : 0) + at * ROWS, ROWS, format, half);
  matmul(a, M, format, LATCH);
  wrong += check(a, 0, M / 2);
  wrong += check(a, M / 2, M / 2);
  printf("mxu %s: %u of %u elements as the formula says\n", format == E5M2 ? "e5m2" : "e4m3", checked - wrong, checked);
  return wrong != 0;
}

static float e2m1_val(uint8_t nibble) {
  static const float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
  const float v = mag[nibble & 7u];
  return (nibble & 8u) ? -v : v;
}
static float e8m0_apply(float sum, uint8_t sa, uint8_t sb) {
  if (sa == 0xff || sb == 0xff) {
    const uint32_t bits = 0x7fc00000u;
    float nan;
    memcpy(&nan, &bits, sizeof nan);
    return nan;
  }
  const int exp = ((int)sa - 127) + ((int)sb - 127);
  const uint32_t scale_bits = (uint32_t)(127 + exp) << 23;
  float scale;
  memcpy(&scale, &scale_bits, sizeof scale);
  return sum * scale;
}
static void place_mx(const uint8_t (*packed)[16], const uint8_t *scales, unsigned first) {
  for (unsigned lane = 0; lane < LANES; lane++) {
    memcpy(spad(lane, IN), packed[first + lane], 16);
    *(uint32_t *)spad(lane, SCALE_IN) = scales[first + lane];
  }
}
static void mx_push_block(const uint8_t (*b)[16], const uint8_t *sb) {
  place_mx(b, sb, LANES);
  k_mxu_scale_mx(spad(0, SCALE_IN), 0, 1, 8, 0);
  if (k_mxu_prep_mx(spad(0, IN), 0, 4, 0, 0) != 4) puts("vmatprep_mx did not take 4 words");
  place_mx(b, sb, 0);
  k_mxu_scale_mx(spad(0, SCALE_IN), 0, 1, 0, 0);
  if (k_mxu_push_mx(spad(0, IN), 0, 4, 0, 0) != 4) puts("vmatpush_mx did not take 4 words");
}
static void mx_matmul_block(const uint8_t (*a)[16], const uint8_t *sa, unsigned latch) {
  place_mx(a, sa, 0);
  k_mxu_scale_mx(spad(0, SCALE_IN), 0, 1, 16, 0);
  if (k_mxu_matmul_mx(spad(0, IN), 0, 4, latch ? 16 : 0, 0) != 4)
    puts("vmatmul_mx did not take 4 words");
}
static void mx_pop_block(float out[LANES][WIDTH]) {
  for (unsigned half = 0; half < 2; half++) {
    if (k_vpop(0, spad(0, OUT), LANES, half ? UPPER : 0, 0) != LANES) puts("vpop did not take LANES rows");
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned row = 0; row < LANES; row++)
        out[row][half * LANES + lane] = *(float *)spad(lane, OUT + 4 * row);
  }
}
static float mx_ref(const uint8_t a[16], uint8_t sa, const uint8_t b[16], uint8_t sb) {
  float sum = 0.0f;
  for (unsigned byte = 0; byte < 16; byte++) {
    sum += e2m1_val(a[byte] & 0xfu) * e2m1_val(b[byte] & 0xfu);
    sum += e2m1_val((a[byte] >> 4) & 0xfu) * e2m1_val((b[byte] >> 4) & 0xfu);
  }
  return e8m0_apply(sum, sa, sb);
}
static unsigned mx_check(const float got[LANES][WIDTH], const float want[LANES][WIDTH], const char *tag) {
  unsigned wrong = 0;
  for (unsigned row = 0; row < LANES; row++)
    for (unsigned col = 0; col < WIDTH; col++, checked++) {
      const uint32_t g = bits_of(got[row][col]), w = bits_of(want[row][col]);
      if (g != w) {
        if (!wrong) printf("%s row %u col %u: got %g (0x%08x), want %g (0x%08x)\n",
                           tag, row, col, (double)got[row][col], g, (double)want[row][col], w);
        wrong++;
      }
    }
  return wrong;
}

static int mxfp4(void) {
  uint8_t a[2][LANES][16], b[2][WIDTH][16], sa[2][LANES], sb[2][WIDTH];
  float got0[LANES][WIDTH], got1[LANES][WIDTH], got_sum[LANES][WIDTH], want[LANES][WIDTH];
  unsigned wrong = 0;

  // 1. K=32 single block with random E2M1 nibbles and per-row/per-column E8M0 scales.
  for (unsigned m = 0; m < LANES; m++) {
    sa[0][m] = (uint8_t)(125 + random_below(6));
    for (unsigned j = 0; j < 16; j++) a[0][m][j] = (uint8_t)random_below(256);
  }
  for (unsigned n = 0; n < WIDTH; n++) {
    sb[0][n] = (uint8_t)(125 + random_below(6));
    for (unsigned j = 0; j < 16; j++) b[0][n][j] = (uint8_t)random_below(256);
  }
  mx_push_block(b[0], sb[0]);
  mx_matmul_block(a[0], sa[0], 1);
  mx_pop_block(got0);
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++) want[m][n] = mx_ref(a[0][m], sa[0][m], b[0][n], sb[0][n]);
  wrong += mx_check(got0, want, "k32");

  // 2a. K=64 fixed vector: all E2M1 = +1.0 (0x22), scales (127, 127) -> 32 and (128, 129) -> 256; sum = 288.
  memset(a, 0x22, sizeof a);
  memset(b, 0x22, sizeof b);
  memset(sa[0], 127, sizeof sa[0]);
  memset(sb[0], 127, sizeof sb[0]);
  memset(sa[1], 128, sizeof sa[1]);
  memset(sb[1], 129, sizeof sb[1]);
  mx_push_block(b[0], sb[0]);
  mx_matmul_block(a[0], sa[0], 1);
  mx_push_block(b[1], sb[1]);
  mx_matmul_block(a[1], sa[1], 1);
  mx_pop_block(got0);
  mx_pop_block(got1);
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++) {
      got_sum[m][n] = got0[m][n] + got1[m][n];
      want[m][n] = 288.0f;
    }
  wrong += mx_check(got_sum, want, "k64-fixed");

  // 3. Same latched weights (block 1: b=0x22, sb=129 -> 4.0) with LATCH=0 and changed A scale (130 -> 8.0): 1024.0.
  memset(sa[1], 130, sizeof sa[1]);
  mx_matmul_block(a[1], sa[1], 0);
  mx_pop_block(got1);
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++) want[m][n] = 1024.0f;
  wrong += mx_check(got1, want, "reuse-a-scale");

  // 2b. K=64 random two blocks with changing scales per block/row/column.
  for (unsigned blk = 0; blk < 2; blk++) {
    for (unsigned m = 0; m < LANES; m++) {
      sa[blk][m] = (uint8_t)(124 + random_below(7));
      for (unsigned j = 0; j < 16; j++) a[blk][m][j] = (uint8_t)random_below(256);
    }
    for (unsigned n = 0; n < WIDTH; n++) {
      sb[blk][n] = (uint8_t)(124 + random_below(7));
      for (unsigned j = 0; j < 16; j++) b[blk][n][j] = (uint8_t)random_below(256);
    }
  }
  mx_push_block(b[0], sb[0]);
  mx_matmul_block(a[0], sa[0], 1);
  mx_pop_block(got0);
  mx_push_block(b[1], sb[1]);
  mx_matmul_block(a[1], sa[1], 1);
  mx_pop_block(got1);
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++) {
      got_sum[m][n] = got0[m][n] + got1[m][n];
      want[m][n] = mx_ref(a[0][m], sa[0][m], b[0][n], sb[0][n]) + mx_ref(a[1][m], sa[1][m], b[1][n], sb[1][n]);
    }
  wrong += mx_check(got_sum, want, "k64-rand");

  // 4. E8M0 0xff (NaN) scale on row 0.
  sa[1][0] = 0xff;
  mx_matmul_block(a[1], sa[1], 0);
  mx_pop_block(got1);
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++) want[m][n] = mx_ref(a[1][m], sa[1][m], b[1][n], sb[1][n]);
  wrong += mx_check(got1, want, "e8m0-nan");

  printf("mxu mxfp4: %u of %u elements as the formula says\n", checked - wrong, checked);
  return wrong != 0;
}

static void place_mx2(const uint8_t (*p0)[16], const uint8_t (*p1)[16], const uint8_t *s0, const uint8_t *s1,
                      unsigned first) {
  for (unsigned lane = 0; lane < LANES; lane++) {
    memcpy(spad(lane, IN), p0[first + lane], 16);
    memcpy(spad(lane, IN + 16), p1[first + lane], 16);
    ((uint8_t *)spad(lane, SCALE_IN))[0] = s0[first + lane];
    ((uint8_t *)spad(lane, SCALE_IN))[1] = s1[first + lane];
  }
}

// On a machine of two arrays, the MXFP4 split of K: each array computes K = 64 (two blocks, vl = 8) with its own
// tile scales (vmatscale_mx), and one vpop of [3] from array 0 sums both arrays.
static int arrays_add_mxfp4(void) {
  uint8_t a[2][2][LANES][16], b[2][2][WIDTH][16], sa[2][2][LANES], sb[2][2][WIDTH];
  float got[LANES][WIDTH], want[LANES][WIDTH];
  for (unsigned t = 0; t < 2; t++)
    for (unsigned k = 0; k < 2; k++) {
      for (unsigned m = 0; m < LANES; m++) {
        sa[t][k][m] = (uint8_t)(125 + random_below(6));
        for (unsigned j = 0; j < 16; j++) a[t][k][m][j] = (uint8_t)random_below(256);
      }
      for (unsigned n = 0; n < WIDTH; n++) {
        sb[t][k][n] = (uint8_t)(125 + random_below(6));
        for (unsigned j = 0; j < 16; j++) b[t][k][n][j] = (uint8_t)random_below(256);
      }
    }
  for (unsigned arr = 0; arr < 2; arr++) {
    place_mx2(b[arr][0], b[arr][1], sb[arr][0], sb[arr][1], LANES);
    k_mxu_scale_mx(spad(0, SCALE_IN), 0, 2, 8 | arr, 0);
    k_mxu_prep_mx(spad(0, IN), 0, 8, arr, 0);
    place_mx2(b[arr][0], b[arr][1], sb[arr][0], sb[arr][1], 0);
    k_mxu_scale_mx(spad(0, SCALE_IN), 0, 2, 0 | arr, 0);
    k_mxu_push_mx(spad(0, IN), 0, 8, arr, 0);
    place_mx2(a[arr][0], a[arr][1], sa[arr][0], sa[arr][1], 0);
    k_mxu_scale_mx(spad(0, SCALE_IN), 0, 2, 16 | arr, 0);
    k_mxu_matmul_mx(spad(0, IN), 0, 8, 16 | arr, 0);
  }
  for (unsigned half = 0; half < 2; half++) {
    k_vpop(0, spad(0, OUT), LANES, (half ? UPPER : 0) | ADDED, 0);
    for (unsigned lane = 0; lane < LANES; lane++)
      for (unsigned row = 0; row < LANES; row++)
        got[row][half * LANES + lane] = *(float *)spad(lane, OUT + 4 * row);
  }
  for (unsigned m = 0; m < LANES; m++)
    for (unsigned n = 0; n < WIDTH; n++)
      want[m][n] =
          (mx_ref(a[0][0][m], sa[0][0][m], b[0][0][n], sb[0][0][n]) +
           mx_ref(a[0][1][m], sa[0][1][m], b[0][1][n], sb[0][1][n])) +
          (mx_ref(a[1][0][m], sa[1][0][m], b[1][0][n], sb[1][0][n]) +
           mx_ref(a[1][1][m], sa[1][1][m], b[1][1][n], sb[1][1][n]));
  const unsigned wrong = mx_check(got, want, "arrays-add-mxfp4");
  printf("mxu arrays added (mxfp4): %u of %u elements as the formula says\n", checked - wrong, checked);
  return wrong != 0;
}

int main(int argc, char **argv) {
  if (argc == 2 && !strcmp(argv[1], "arrays")) return arrays();
  if (argc == 2 && !strcmp(argv[1], "arrays-add")) return arrays_add(BF16);
  if (argc == 2 && !strcmp(argv[1], "arrays-add-int8")) return arrays_add(INT8);
  if (argc == 2 && !strcmp(argv[1], "arrays-add-mxfp4")) return arrays_add_mxfp4();
  if (argc == 2 && !strcmp(argv[1], "int8")) return int8();
  if (argc == 2 && !strcmp(argv[1], "e4m3")) return fp8(E4M3);
  if (argc == 2 && !strcmp(argv[1], "e5m2")) return array_on = 2, fp8(E5M2);
  if (argc == 2 && !strcmp(argv[1], "mxfp4")) return mxfp4();
  if (argc == 2) return refused(argv[1]);
  enum { M = 16 };
  static float a[M][WIDTH], low[M][WIDTH], b[3][WIDTH][WIDTH], slab[SLAB][WIDTH];
  unsigned wrong = 0;
  for (unsigned format = SINGLE; format <= BF16; format += BF16 - SINGLE) {
    for (unsigned row = 0; row < M; row++)
      for (unsigned k = 0; k < WIDTH; k++) {
        a[row][k] = value();
        low[row][k] = k < LANES ? a[row][k] : 0;
      }
    for (unsigned tile = 0; tile < 3; tile++)
      for (unsigned k = 0; k < WIDTH; k++)
        for (unsigned column = 0; column < WIDTH; column++)
          b[tile][k][column] = value();
    for (unsigned k = 0; k < SLAB; k++)
      for (unsigned column = 0; column < WIDTH; column++)
        slab[k][column] = value();
    // A tile, both halves of the depth, which the first vmatmul latches.
    push_half(b[0], format, PUSH1);
    push_half(b[0], format, PUSH2);
    matmul(a, 2, format, LATCH);
    wrong += check(a, 0, 2);
    // The next tile, a slab at a time between vmatmuls that do not latch: they compute with the tile before.
    for (unsigned half = PUSH1; half <= PUSH2; half += PUSH1)
      for (unsigned at = LANES / SLAB; at-- > 0;) {
        push(b[1] + (half == PUSH2 ? LANES : 0) + at * SLAB, SLAB, format, half);
        matmul(a + 2, 2, format, 0);
        wrong += check(a, 2, 2);
      }
    // A vmatmul that latches: the next tile is the one computed with.
    matmul(a, M, format, LATCH);
    wrong += check(a, 0, M / 2);
    wrong += check(a, M / 2, M / 2);
    // A tile LANES deep, as the v6e's K = 128: only the first half of the depth pushed, and an input whose half
    // under the vmatprep is zeros, so that the tile before's weights the second half still holds take no part.
    push_half(b[2], format, PUSH1);
    matmul(low, 4, format, LATCH);
    wrong += check(low, 0, 4);
    // The second half alone: a slab moves its rows down, the deepest are gone, and the first half is as it was.
    push(slab, SLAB, format, PUSH2);
    matmul(a, 4, format, LATCH);
    wrong += check(a, 0, 4);
    // The two orders of the v6e's bundles (bundle: op). 43 vmatprep.subr / 44 vmatprep.mubr / 45 vmatpush2: the
    // inputs' upper half waits under the weights' pushes, here every push of the second half, until 64
    // vmatmul.mubr.vlgmr takes it. 63 vmatprep.subr / 64 vmatmul.vlgmr / 65 vmatpush1: the next tile's weights wait
    // under that vmatmul, which computes with the tile before, and the vmatpush1 after it takes them.
    push_half(b[0], format, PUSH1);
    for (unsigned at = LANES / SLAB; at-- > 0;) {
      prep(b[0] + LANES + at * SLAB, SLAB, format, 0);
      if (at == LANES / SLAB - 1) prep(a + 4, 2, format, INPUTS);
      stage(b[0] + LANES + at * SLAB, SLAB, PUSH2);
      bring(k_vmatpush, b[0] + LANES + at * SLAB, SLAB, format, PUSH2);
    }
    prep(b[2] + LANES - SLAB, SLAB, format, 0);
    memcpy(active[array_on], staged[array_on], sizeof active[0]);
    bring(k_vmatmul, a + 4, 2, format, LATCH);
    stage(b[2] + LANES - SLAB, SLAB, PUSH1);
    bring(k_vmatpush, b[2] + LANES - SLAB, SLAB, format, PUSH1);
    wrong += check(a, 4, 2);
    matmul(a + 6, 2, format, LATCH);
    wrong += check(a, 6, 2);
  }
  printf("mxu: %u of %u elements as the formula says\n", checked - wrong, checked);
  return wrong != 0;
}
