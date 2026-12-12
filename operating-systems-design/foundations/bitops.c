/*
* Names: Ryan Amir, Gian Cases
* Course: CS 416 Operating Systems Design
*/
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define NUM_TOP_BITS 4 //top bits to extract
#define BITMAP_SIZE 4 //size of the bitmap array
#define SET_BIT_INDEX 17 //bit index to set
#define GET_BIT_INDEX 17 //bit index to read

#define NO_CLEAR_BIT 32u  /* not a real bit index; used when nothing is found */

static unsigned int myaddress = 4026544704;   // Binary  would be 11110000000000000011001001000000

static unsigned int highest_set_bit(unsigned int value)
{
    return (unsigned int)(31 - __builtin_clz(value));
}

/*
 * Function 1: EXTRACTING FIRST CLEAR BIT TO THE RIGHT OF MSB
 * Note: As per project specifications, use of for loop is not allowed.
 * Computed with bit operations instead of walking bits one at a time.
 */
static unsigned int first_clear_bit(unsigned int value)
{
    if (value == 0) {
        return NO_CLEAR_BIT;
    }

    unsigned int msb = highest_set_bit(value);
    unsigned int below_msb = (msb == 0) ? 0u : ((1u << msb) - 1u);
    unsigned int clear_bits = ~value & below_msb;

    if (clear_bits == 0) {
        return NO_CLEAR_BIT;
    }

    return highest_set_bit(clear_bits);
}


/*
 * Function 2: SETTING A BIT AT AN INDEX
 * Function to set a bit at "index" bitmap
 */
static void set_bit_at_index(char *bitmap, int index)
{
    unsigned char *bits = (unsigned char *)bitmap;
    bits[index / 8] |= (unsigned char)(1u << (index % 8));
}


/*
 * Function 3: GETTING A BIT AT AN INDEX
 * Function to get a bit at "index"
 */
static int get_bit_at_index(char *bitmap, int index)
{
    const unsigned char *bits = (const unsigned char *)bitmap;
    return (bits[index / 8] >> (index % 8)) & 1;
}


int main () {

    /*
     * Function 1: Finding the location of the first clear bit. Suppose your
     * input is decimal 22 (binary 10110), it should return value 3
    */
    unsigned int clear_bit_loc = first_clear_bit (myaddress);
    printf("Function 1: Clear bit location %u \n", clear_bit_loc);
    printf("\n");

    /*
     * Function 2 and 3: Checking if a bit is set or not
     */
    char *bitmap = (char *)malloc(BITMAP_SIZE);  //We can store 32 bits (4*8-bit per character)
    memset(bitmap,0, BITMAP_SIZE); //clear everything

    /*
     * Let's try to set the bit
     */
    set_bit_at_index(bitmap, SET_BIT_INDEX);

    /*
     * Let's try to read bit)
     */
    printf("Function 3: The value at %dth location %d\n",
            GET_BIT_INDEX, get_bit_at_index(bitmap, GET_BIT_INDEX));

    return 0;
}
