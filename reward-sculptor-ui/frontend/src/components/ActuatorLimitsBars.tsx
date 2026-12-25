import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { utilColor, type Row } from "@/components/ActuatorLimitsCard";

/** The bars on their own, so that recharts loads only when there is data to
 *  draw. Load this file with `import()`. */
export default function ActuatorLimitsBars({
  unit, data, maxUtil,
}: { unit: string; data: Row[]; maxUtil: number }) {
  return (
    <ResponsiveContainer width="100%" height="100%">
      <BarChart
        data={data}
        layout="vertical"
        margin={{ top: 4, right: 44, bottom: 4, left: 4 }}
      >
        <XAxis
          type="number"
          domain={[0, maxUtil]}
          tickFormatter={(v) => `${Math.round(v * 100)}%`}
          tick={{ fontSize: 10, fill: "var(--body)" }}
        />
        <YAxis
          type="category"
          dataKey="name"
          width={148}
          tick={{ fontSize: 9.5, fill: "var(--body)" }}
          interval={0}
        />
        <Tooltip
          cursor={{ fill: "var(--canvas-soft)" }}
          contentStyle={{
            fontSize: 11,
            padding: "4px 8px",
            border: "1px solid var(--hairline)",
            background: "var(--canvas)",
          }}
          formatter={(v: number, _n, p: { payload?: Row }) => [
            `${Math.round(v * 100)}%  (${p.payload?.raw} / ${p.payload?.limit} ${unit})`,
            "p99 utilization",
          ]}
        />
        <ReferenceLine
          x={1.0}
          stroke="var(--st-rose)"
          strokeDasharray="3 3"
          label={{ value: "limit", fontSize: 10, fill: "var(--st-rose)", position: "right" }}
        />
        <Bar dataKey="util" isAnimationActive={false} radius={[0, 2, 2, 0]}>
          {data.map((d, i) => (
            <Cell key={i} fill={utilColor(d.util)} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}
