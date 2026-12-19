/* Read the real VGA text screen after a failed game launch, including output
 * which deliberately bypasses redirected stdout and stderr. */
#include <dpmi.h>
#include <sys/movedata.h>
#include <stdint.h>
#include <stdio.h>

int main(void)
{
    __dpmi_regs regs = {0};
    regs.h.ah = 0x0f;
    __dpmi_int(0x10, &regs);
    if ((regs.h.al & 0x7f) != 3) return 1;

    uint16_t cells[25][80];
    dosmemget(0xb8000u + (unsigned)regs.h.bh*4096u, sizeof cells, cells);
    FILE *file = fopen("CONSOLE.TXT", "w");
    if (!file) return 1;
    for (unsigned row=0; row<25; ++row) {
        for (unsigned col=0; col<80; ++col) fputc(cells[row][col]&255, file);
        fputc('\n', file);
    }
    return fclose(file) != 0;
}
