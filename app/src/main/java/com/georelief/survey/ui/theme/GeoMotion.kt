package com.georelief.survey.ui.theme

import androidx.compose.animation.core.FiniteAnimationSpec
import androidx.compose.animation.core.spring

/**
 * GeoRelief 的运动令牌：全部走弹簧物理，而不是固定时长 + 缓动。
 *
 * - [page] 页面级进出（欠阻尼 0.82，末段有极轻的过冲）
 * - [pop] 弹层/卡片弹出（更弹）
 * - [press] 按压反馈（很硬，几乎不回弹）
 * - [fade] 只用于透明度——透明度过冲会看起来像闪屏，所以给足阻尼
 */
object GeoMotion {
    fun <T> page(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.82f, stiffness = 380f)

    fun <T> pop(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.62f, stiffness = 300f)

    fun <T> press(): FiniteAnimationSpec<T> = spring(dampingRatio = 0.55f, stiffness = 620f)

    fun <T> fade(): FiniteAnimationSpec<T> = spring(dampingRatio = 1f, stiffness = 500f)

    /** 预测性返回时，当前页缩到这个比例的观感最像系统原生。 */
    const val BACK_PREVIEW_SCALE = 0.05f

    /** 预测性返回时页面淡出的强度（0.18 = 最多暗 18%）。 */
    const val BACK_PREVIEW_FADE = 0.18f
}
