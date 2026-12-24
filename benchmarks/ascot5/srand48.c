/* Preloaded into ascot5_main (LD_PRELOAD): give its markers another random stream.
 *
 * ASCOT5 starts every simulation with srand48(0). That call, and only that one, gets the
 * seed of ASCOT5_SEED here; the seeds from the clock (the names of the runs) pass
 * unchanged. The seed is written to the file ASCOT5_SEED_RECORD, by which the caller
 * knows that it was used. */
#include <stdio.h>
#include <stdlib.h>

void srand48(long seed) {
    const char* wanted = getenv("ASCOT5_SEED");
    const char* record = getenv("ASCOT5_SEED_RECORD");
    unsigned long value = (unsigned long)seed;
    if(seed == 0 && wanted && record) {
        value = strtoul(wanted, NULL, 10);
        FILE* f = fopen(record, "w");
        if(f) {
            fprintf(f, "%lu\n", value);
            fclose(f);
        }
    }
    /* the state srand48 sets: the low 32 bits of the seed above 0x330e */
    unsigned short state[3] = {0x330e, (unsigned short)value, (unsigned short)(value >> 16)};
    seed48(state);
}
