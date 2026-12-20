package com.georelief.survey.ui.theme

import androidx.compose.animation.core.FiniteAnimationSpec
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.spring

/**
 * GeoRelief 的运动令牌：统一采用弹簧物理，兼顾响应速度与高帧率顺滑度。
 *
 * - [page] 页面级进出（轻微欠阻尼 0.84，收尾利落不拖沓）
 * - [pop] 弹层/卡片/进度胶囊展开（更有弹性）
 * - [press] 按钮与卡片按压回弹（高刚度即时反馈）
 * - [snappy] 标签/选中态/开关切换（快速到位）
 * - [gentle] 数值、进度、视角回正等柔和跟随
 * - [fade] 仅用于透明度（临界阻尼 1.0，杜绝过冲闪烁）
 */
object GeoMotion {
    fun <T> page(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.84f, stiffness = 420f)

    fun <T> pop(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.68f, stiffness = 360f)

    fun <T> press(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.60f, stiffness = 680f)

    fun <T> snappy(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.82f, stiffness = 560f)

    fun <T> gentle(): FiniteAnimationSpec<T> = spring(
        dampingRatio = Spring.DampingRatioNoBouncy,
        stiffness = 240f
    )

    fun <T> fade(): FiniteAnimationSpec<T> = spring(dampingRatio = 1f, stiffness = 540f)

    /** 预测性返回时，当前页缩到这个比例的观感最像系统原生。 */
    const val BACK_PREVIEW_SCALE = 0.05f

    /** 预测性返回时页面淡出的强度（0.18 = 最多暗 18%）。 */
    const val BACK_PREVIEW_FADE = 0.18f
}
