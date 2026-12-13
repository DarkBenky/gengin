#include "tile.h"

typedef struct {
	int dstX;
	int dstY;
	int srcX;
	int srcY;
	int width;
	int height;
} TileClip;

static int clipScaledTile(Tile tile, int dstWidth, int dstHeight, int x, int y, float scaleX, float scaleY, TileClip *clip) {
	int scaledW = (int)(tile.width * scaleX);
	int scaledH = (int)(tile.height * scaleY);
	int dstX = x;
	int dstY = y;
	int srcX = 0;
	int srcY = 0;

	// Clip left/top against dst
	if (dstX < 0) {
		srcX -= (int)(dstX / scaleX);
		scaledW += dstX;
		dstX = 0;
	}
	if (dstY < 0) {
		srcY -= (int)(dstY / scaleY);
		scaledH += dstY;
		dstY = 0;
	}

	// Clip right/bottom against dst
	if (dstX + scaledW > dstWidth) scaledW = dstWidth - dstX;
	if (dstY + scaledH > dstHeight) scaledH = dstHeight - dstY;

	clip->dstX = dstX;
	clip->dstY = dstY;
	clip->srcX = srcX;
	clip->srcY = srcY;
	clip->width = scaledW;
	clip->height = scaledH;
	return scaledW > 0 && scaledH > 0;
}

static inline uint32 tilePixelScaled(Tile tile, const TileClip *clip, int row, int col, float scaleX, float scaleY) {
	int srcCol = clip->srcX + (int)(col / scaleX);
	int srcRow = clip->srcY + (int)(row / scaleY);
	return tile.pixels[srcRow * tile.width + srcCol];
}

void drawTileColorScaled(uint32 *dst, int dstWidth, int dstHeight, Tile tile, int x, int y, float scaleX, float scaleY, uint32 color) {
	TileClip clip;
	if (!clipScaledTile(tile, dstWidth, dstHeight, x, y, scaleX, scaleY, &clip)) return;

	for (int row = 0; row < clip.height; row++) {
		for (int col = 0; col < clip.width; col++) {
			uint32 src = tilePixelScaled(tile, &clip, row, col, scaleX, scaleY);
			if (src != 0x00000000)
				dst[(clip.dstY + row) * dstWidth + (clip.dstX + col)] = color;
		}
	}
}

void drawTileColorScaledHdr(float3 *dst, int dstWidth, int dstHeight, Tile tile, int x, int y, float scaleX, float scaleY, float3 color) {
	TileClip clip;
	if (!clipScaledTile(tile, dstWidth, dstHeight, x, y, scaleX, scaleY, &clip)) return;

	for (int row = 0; row < clip.height; row++) {
		for (int col = 0; col < clip.width; col++) {
			uint32 src = tilePixelScaled(tile, &clip, row, col, scaleX, scaleY);
			if (src != 0x00000000)
				dst[(clip.dstY + row) * dstWidth + (clip.dstX + col)] = color;
		}
	}
}