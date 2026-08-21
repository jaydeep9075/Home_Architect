import React from "react";
import { act, render, screen } from "@testing-library/react";

import PlanCanvas from "./PlanCanvas";
import type { LayoutData } from "./types";

interface MockNode {
  x: () => number;
  y: () => number;
  width: () => number;
  height: () => number;
  scaleX: (value?: number) => number;
  scaleY: (value?: number) => number;
}

jest.mock("react-konva", () => {
  const ReactLocal: typeof import("react") = require("react");
  const rectPropsMap = new Map<string, Record<string, unknown>>();

  const passthrough =
    (tag: string) =>
    ({ children, ...props }: { children?: React.ReactNode } & Record<string, unknown>) =>
      ReactLocal.createElement(tag, props, children);

  const Stage = passthrough("div");
  const Layer = passthrough("div");
  const Group = passthrough("div");
  const Line = passthrough("div");
  const Text = ({ text, ...props }: { text?: string } & Record<string, unknown>) =>
    ReactLocal.createElement("div", props, text);

  const Rect = ReactLocal.forwardRef<object, Record<string, unknown>>((props, ref) => {
    const testId = String(props["data-testid"]);
    rectPropsMap.set(testId, props);
    ReactLocal.useImperativeHandle(ref, () => ({
      dummy: true,
    }));
    return ReactLocal.createElement("div", {
      "data-testid": props["data-testid"],
      onClick: props.onClick,
    });
  });

  const Transformer = ReactLocal.forwardRef<object, Record<string, unknown>>((_props, ref) => {
    ReactLocal.useImperativeHandle(ref, () => ({
      nodes: jest.fn(),
      getLayer: () => ({ batchDraw: jest.fn() }),
    }));
    return ReactLocal.createElement("div", { "data-testid": "transformer" });
  });

  return {
    Stage,
    Layer,
    Group,
    Line,
    Rect,
    Text,
    Transformer,
    __mock: {
      getRectProps: (testId: string) => rectPropsMap.get(testId),
      clearRectProps: () => rectPropsMap.clear(),
    },
  };
});

const { __mock } = jest.requireMock("react-konva") as {
  __mock: {
    getRectProps: (testId: string) => Record<string, unknown> | undefined;
    clearRectProps: () => void;
  };
};

const BASE_LAYOUT: LayoutData = {
  rooms: [
    {
      room_type: "kitchen",
      x_ft: 0,
      y_ft: 0,
      width_ft: 8,
      height_ft: 6,
      rotation_deg: 0,
      door_positions: [],
    },
  ],
  plot_width_ft: 20,
  plot_depth_ft: 20,
};

function makeDragNode(x: number, y: number): MockNode {
  return {
    x: () => x,
    y: () => y,
    width: () => 80,
    height: () => 60,
    scaleX: () => 1,
    scaleY: () => 1,
  };
}

function makeTransformNode(widthPx: number, heightPx: number, sx: number, sy: number): MockNode {
  let scaleX = sx;
  let scaleY = sy;
  return {
    x: () => 0,
    y: () => 0,
    width: () => widthPx,
    height: () => heightPx,
    scaleX: (value?: number) => {
      if (typeof value === "number") {
        scaleX = value;
      }
      return scaleX;
    },
    scaleY: (value?: number) => {
      if (typeof value === "number") {
        scaleY = value;
      }
      return scaleY;
    },
  };
}

describe("PlanCanvas", () => {
  beforeEach(() => {
    __mock.clearRectProps();
  });

  test("snaps drag moves to 0.25 ft grid", () => {
    const onEditComplete = jest.fn();
    render(
      <PlanCanvas
        initialLayout={BASE_LAYOUT}
        minAreaByRoomType={{ kitchen: 30 }}
        onEditComplete={onEditComplete}
      />,
    );

    const rectProps = __mock.getRectProps("room-rect-0") as {
      onDragEnd: (event: { target: MockNode }) => void;
    };

    act(() => {
      rectProps.onDragEnd({ target: makeDragNode(13, 87) });
    });

    expect(onEditComplete).toHaveBeenCalledTimes(1);
    const payload = onEditComplete.mock.calls[0][0] as LayoutData;
    expect(payload.rooms[0].x_ft).toBeCloseTo(1.25, 5);
    expect(payload.rooms[0].y_ft).toBeCloseTo(5.25, 5);
    expect(payload.rooms[0].x_ft % 0.25).toBeCloseTo(0, 5);
    expect(payload.rooms[0].y_ft % 0.25).toBeCloseTo(0, 5);
  });

  test("rejects resize below min area and shows warning", () => {
    const onEditComplete = jest.fn();
    render(
      <PlanCanvas
        initialLayout={BASE_LAYOUT}
        minAreaByRoomType={{ kitchen: 45 }}
        onEditComplete={onEditComplete}
      />,
    );

    const rectProps = __mock.getRectProps("room-rect-0") as {
      onTransformEnd: (event: { target: MockNode }) => void;
    };

    act(() => {
      rectProps.onTransformEnd({ target: makeTransformNode(80, 60, 0.75, 1) });
    });

    expect(onEditComplete).not.toHaveBeenCalled();
    expect(screen.getByTestId("resize-warning")).toHaveTextContent(
      "Below minimum kitchen area - 45 sqft required",
    );
  });

  test("fires onEditComplete with updated dimensions on valid resize", () => {
    const onEditComplete = jest.fn();
    render(
      <PlanCanvas
        initialLayout={BASE_LAYOUT}
        minAreaByRoomType={{ kitchen: 30 }}
        onEditComplete={onEditComplete}
      />,
    );

    const rectProps = __mock.getRectProps("room-rect-0") as {
      onTransformEnd: (event: { target: MockNode }) => void;
    };

    act(() => {
      rectProps.onTransformEnd({ target: makeTransformNode(80, 60, 1.25, 1) });
    });

    expect(onEditComplete).toHaveBeenCalledTimes(1);
    const payload = onEditComplete.mock.calls[0][0] as LayoutData;
    expect(payload.rooms[0].width_ft).toBeCloseTo(10, 5);
    expect(payload.rooms[0].height_ft).toBeCloseTo(6, 5);
  });
});
