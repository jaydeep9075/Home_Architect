/**
 * Client-side mirrors of backend room geometry for editor interactions.
 */

export type WallSide = "N" | "S" | "E" | "W";

export interface DoorPosition {
	x_ft: number;
	y_ft: number;
	wall: WallSide;
}

export interface RoomPlacement {
	room_type: string;
	x_ft: number;
	y_ft: number;
	width_ft: number;
	height_ft: number;
	rotation_deg?: 0 | 90;
	door_positions?: DoorPosition[];
}

export interface LayoutData {
	rooms: RoomPlacement[];
	plot_width_ft: number;
	plot_depth_ft: number;
}

export type MinAreaByRoomType = Record<string, number>;

export interface WallSegment {
	x1_ft: number;
	y1_ft: number;
	x2_ft: number;
	y2_ft: number;
	wallType: "external" | "internal";
}
